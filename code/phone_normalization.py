"""Phone aliases used by the archived MDD comparisons and feedback audit."""

MDD_PHONE_ALIASES = {
    "\u0261": "g",
    "\u0279": "r",
    "\u027e": "r",
    "\u025a": "\u0259r",
    "\u025d": "\u0259r",
}
MDD_DELETION_ALIASES = {
    "delete", "deleted", "<deleted>", "<delete>", "deletion",
    "del", "\u2205", "eps", "<eps>",
}


def normalize_mdd_phone(value: str | None) -> str:
    """Preserve the historical MDD corpus conversion and its blank output."""
    phone = str(value or "").strip()
    if phone.lower() in MDD_DELETION_ALIASES:
        return "<delete>"
    return MDD_PHONE_ALIASES.get(phone, phone)
