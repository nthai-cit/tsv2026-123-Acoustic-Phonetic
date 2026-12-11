
"""Focused regressions for the versioned automated feedback audit."""
import copy
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

import evaluate_option_b_automated_audit as evaluator
import run_option_b_llm_audit as generator
from phone_normalization import normalize_mdd_phone


def output(**overrides):
    return {
        "claimed_target_phone": "d",
        "claimed_status": "substitution",
        "claimed_observed_phone": "t",
        "diagnosis": "A short diagnosis.",
        "correction_steps": ["Practice the target.", "Listen and repeat."],
        **overrides,
    }


class ResponseTests(unittest.TestCase):
    def test_strict_json_and_exact_schema(self):
        text = json.dumps(output())
        self.assertEqual(generator.parse_structured_response(text)[1:], (True, True))
        for bad in ("[]" , f"```json\n{text}\n```", "comment " + text, text[:-1] + ',"diagnosis":"again"}'):
            with self.subTest(bad=bad):
                self.assertEqual(generator.parse_structured_response(bad)[1:], (False, False))
        for bad in (output(extra=4), output(claimed_target_phone=42), output(claimed_observed_phone=42),
                    output(claimed_status=" SUBSTITUTION "), output(correction_steps=[42])):
            with self.subTest(bad=bad):
                self.assertEqual(generator.parse_structured_response(json.dumps(bad))[1:], (True, False))
        self.assertEqual(generator.parse_structured_response('{"value": NaN}')[1:], (False, False))

    def test_reference_scores_require_valid_raw_response(self):
        base = {
            "pipeline": "F-STR", "item_id": "X", "stratum": "S1", "speaker_id": "X", "l1": "X",
            "word": "dog", "canonical_target": "d", "human_op": "substitute", "human_ref_label": "t",
            "y_error": 1, "route_p4b": "articulatory", "s2_pred_label": "t",
            # Saved flags and fields cannot override what reparsing establishes.
            "strict_json_ok": True, "schema_ok": True, **output(),
        }
        text = json.dumps(output())
        cases = [
            (None, 0, 0, 0),
            ("prefix " + text, 0, 0, 0),
            (text[:-1] + ',"claimed_status":"substitution"}', 0, 0, 0),
            (json.dumps(output(extra=True)), 1, 0, 0),
            (json.dumps(output(correction_steps=[1])), 1, 0, 0),
            (json.dumps(output(claimed_observed_phone=None)), 1, 1, 1),
            (text, 1, 1, 1),
        ]
        for raw, json_ok, schema_ok, expected_m5 in cases:
            with self.subTest(raw=raw):
                scored = evaluator.evaluate_record({**base, "raw_response": raw})
                self.assertEqual(scored["m1_json"], json_ok)
                self.assertEqual(scored["m2_schema"], schema_ok)
                self.assertEqual(scored["m3_tgt_norm"], schema_ok)
                self.assertEqual(scored["m4_pred_ref_ok"], int(raw == text))
                self.assertEqual(scored["m5_errtype_ok"], expected_m5)

    def test_strict_specific_substitution(self):
        reference = {"y_error": 1, "canonical_target": "d", "human_op": "substitute", "human_ref_label": "t"}
        self.assertTrue(evaluator.exact_reference_match(reference, output(claimed_observed_phone="/t/")))
        for bad in (
            output(claimed_target_phone="s"), output(claimed_status="deletion"),
            output(claimed_status="uncertain"), output(claimed_observed_phone="t or s"),
            output(claimed_observed_phone=None), output(claimed_observed_phone="err"),
        ):
            with self.subTest(bad=bad):
                self.assertFalse(evaluator.exact_reference_match(reference, bad))
        self.assertFalse(evaluator.exact_reference_match({**reference, "y_error": 0}, output()))
        for symbol in ("d", "err", "no-inventory-label"):
            self.assertFalse(evaluator.exact_reference_match(
                {**reference, "human_ref_label": symbol}, output(claimed_observed_phone=symbol)
            ))
        self.assertFalse(evaluator.exact_reference_match({**reference, "canonical_target": ""}, output()))

    def test_literal_deletion(self):
        reference = {"y_error": 1, "canonical_target": "d", "human_op": "delete", "human_ref_label": "<delete>"}
        for symbol in ("<delete>", None, "<delete> text", "omitted"):
            with self.subTest(symbol=symbol):
                response = output(claimed_status="deletion", claimed_observed_phone=symbol)
                self.assertEqual(evaluator.exact_reference_match(reference, response), symbol == "<delete>")

    def test_shared_mdd_and_strict_feedback_normalization(self):
        for alias, canonical in (("ɡ", "g"), ("ɹ", "r"), ("ɾ", "r"), ("ɚ", "ər"), ("ɝ", "ər")):
            with self.subTest(alias=alias):
                self.assertEqual(normalize_mdd_phone(alias), canonical)
                self.assertEqual(evaluator.norm_phone_token(f"/{alias}/"), canonical)
        self.assertEqual(evaluator.norm_phone_token("ERR"), "ər")
        self.assertEqual(evaluator.norm_phone_token("err"), "err")
        self.assertEqual(evaluator.norm_phone_token("[JH]"), "dʒ")
        self.assertEqual(evaluator.norm_phone_token("<delete>"), "<delete>")
        for malformed in ("null", "t or s", "<delete> blah", "/<delete>/", "[t", ""):
            self.assertIsNone(evaluator.norm_phone_token(malformed))

    def test_reference_error_match_is_separate_from_route_and_prose(self):
        base = {
            "pipeline": "F-STR", "item_id": "X", "stratum": "S5", "speaker_id": "X", "l1": "X",
            "word": "dog", "canonical_target": "d", "human_op": "substitute", "human_ref_label": "t",
            "y_error": 1, "route_p4b": "none",
        }
        response = output(
            claimed_status="match", claimed_observed_phone=None, diagnosis="No error flagged.", correction_steps=[]
        )
        row = evaluator.evaluate_record({**base, "raw_response": json.dumps(response)})
        self.assertEqual(row["m9_false_match"], 1)
        self.assertEqual(row["m9_error_review_reach"], 0)
        self.assertEqual(row["m10b_joint_struct_lex_ok"], 1)
        row = evaluator.evaluate_record({
            **base, "raw_response": json.dumps({**response, "claimed_observed_phone": "null"})
        })
        self.assertEqual(row["m9_false_match"], 1)
        self.assertEqual(row["m7_unsup_json"], 1)
        self.assertEqual(row["m10b_joint_struct_lex_ok"], 0)

    def test_m11_expected_status_and_literal_null(self):
        base = {
            "pipeline": "F-STR", "item_id": "X", "stratum": "S6", "speaker_id": "X", "l1": "X",
            "word": "dog", "canonical_target": "d", "human_op": "match", "human_ref_label": "d",
            "y_error": 0, "route_p4b": "none",
        }
        for status, observed, expected in (("match", None, 1), ("uncertain", None, 0), ("match", "null", 0)):
            response = output(claimed_status=status, claimed_observed_phone=observed, correction_steps=[])
            row = evaluator.evaluate_record({**base, "raw_response": json.dumps(response)})
            self.assertEqual(row["exp_requires_null_observed"], 1)
            self.assertEqual(row["m11_null_observed_ok"], expected)

    def test_exact_mcnemar_and_holm(self):
        zero = np.zeros(4, dtype=int)
        one = np.ones(4, dtype=int)
        self.assertEqual(evaluator.mcnemar_exact(zero, one), (0, 4, 0.125))
        self.assertEqual(evaluator.mcnemar_exact(one, zero), (4, 0, 0.125))
        self.assertEqual(evaluator.mcnemar_exact(zero, zero), (0, 0, 1.0))
        np.testing.assert_allclose(evaluator.holm_bonferroni([0.03, 0.01, 0.02]), [0.04, 0.03, 0.04])


class ArchivedOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = Path(__file__).resolve().parents[1] / "supplementary_tables"
        cls.manifest = generator.read_manifest(fixtures / generator.MANIFEST_CSV.name)
        cls.records = generator.read_jsonl(fixtures / evaluator.DEFAULT_JSONL.name)

    def test_archive_and_reference_counts(self):
        validated = generator.validate_record_set(
            self.records, self.manifest, generator.ARCHIVED_PAYLOAD_SCHEMA, complete=True
        )
        self.assertEqual(len(validated), 360)
        counts = Counter()
        false_matches = Counter()
        false_s5 = Counter()
        for record in validated.values():
            pipe = evaluator.RAW_TO_PIPE[record["condition"]]
            raw = {**record, "pipeline": pipe}
            evaluated = evaluator.evaluate_record(raw)
            self.assertTrue(evaluated["m1_json"] and evaluated["m2_schema"])
            counts[pipe] += evaluated["m4_pred_ref_ok"]
            false_matches[pipe] += evaluated["m9_false_match"]
            if evaluated["stratum"] == "S5_missed_or_borderline_error":
                false_s5[pipe] += evaluated["m9_false_match"]
            if pipe == "F-STR":
                template = evaluator.evaluate_record(evaluator.build_deterministic_fdet_record(raw))
                counts["F-DET"] += template["m4_pred_ref_ok"]
                false_matches["F-DET"] += template["m9_false_match"]
                if template["stratum"] == "S5_missed_or_borderline_error":
                    false_s5["F-DET"] += template["m9_false_match"]
        self.assertEqual(counts, {"F-TXT": 0, "F-CTC": 9, "F-STR": 40, "F-DET": 40})
        self.assertEqual(false_matches, {"F-TXT": 0, "F-CTC": 45, "F-STR": 10, "F-DET": 10})
        self.assertEqual(false_s5, {"F-TXT": 0, "F-CTC": 14, "F-STR": 10, "F-DET": 10})

    def test_archive_rejects_duplicate_and_nested_labels(self):
        version = generator.ARCHIVED_PAYLOAD_SCHEMA
        with self.assertRaisesRegex(ValueError, "Duplicate item"):
            generator.validate_record_set([self.records[0]] * 2, self.manifest, version, complete=False)
        bad = copy.deepcopy(self.records[0])
        bad["input_payload"]["nested"] = [{"human_ref_label": "z"}]
        with self.assertRaisesRegex(ValueError, "Reference keys"):
            generator.validate_record_set([bad], self.manifest, version, complete=False)
        bad = copy.deepcopy(self.records[0])
        bad["input_payload"]["target_word"] = "modified"
        with self.assertRaisesRegex(ValueError, "Payload differs"):
            generator.validate_record_set([bad], self.manifest, version, complete=False)

    def test_cautious_payload_differentiates_guard_and_bypass(self):
        seen = Counter()
        for row in self.manifest.values():
            if row["route_p4b"] != "cautious_hint":
                continue
            payload = generator.build_condition_payload(row, generator.CONDITIONS[2])
            stage2 = payload["stage2_diagnosis"]
            self.assertIsNone(stage2["predicted_observed_code"])
            self.assertEqual(stage2["invoked"], row["s1_flagged"] == "1")
            self.assertNotIn("stage2_max_score", stage2)
            seen[stage2["invoked"]] += 1
        self.assertEqual(seen, {False: 20, True: 20})


if __name__ == "__main__":
    unittest.main()

