"""Give every answer a status. The default is review: an answer has to earn acceptance.

  accept   the page proves the value; or three reads that fail differently agree (question,
           shifted page, whole page) and OCR finds the same text
  abstain  no answer is given, because independent reads agree that the page does not show one
  review   anything else, always with the reason
"""


def decide(r):
    """r is a record from features.py."""
    state = r["direct"][0]
    amounts = [c for c in r.get("conflicts", []) if "GSTIN" not in c]
    is_gstin = r["id"].endswith(".gstin")
    if state == "unparsed":
        return "review", ["Patram's answer could not be parsed"]
    if r.get("doubts"):
        return "review", r["doubts"]
    if r.get("proven"):
        return "accept", ["proven from the page"]
    if is_gstin and state == "answered":
        return "review", ["GSTIN fails its check digit or the two reads differ"]
    if r["kind"] == "number" and amounts:
        return "review", amounts
    if not r["view_agrees"]:
        return "review", ["the answer changed when the page was shifted"]
    if state == "absent":
        # Without a full-page read, "not found" is unsupported.
        if r.get("page_absent"):
            return "abstain", ["not found on the page by any read"]
        return "review", ["not found, but no full-page read confirms that"]
    if "page_agrees" in r and not r["page_agrees"]:
        return "review", ["the full-page read gives a different value"]
    if r.get("printed") and r.get("page_agrees"):
        return "accept", ["all Patram reads agree and OCR finds the same text"]
    return "review", ["no independent proof on the page"]
