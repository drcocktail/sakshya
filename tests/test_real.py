from io import BytesIO

from PIL import Image

from sakshya.real import alike, check_digit, comma, day, half, indian, right, save, shrink


def q(kind, gold, **meta):
    return dict(gold=gold, kind=kind, meta=meta)


def test_grading():
    assert comma("1,35") == "1.35" and comma("1.234,50") == "1234.50" and comma("1,23,456") == "1,23,456" and comma("5,728.00") == "5,728.00"
    assert right(q("number", "1.35"), "answered", "1,35 €") and right(q("number", "5728.00"), "answered", "₹5,728")
    assert not right(q("number", "5728.00"), "answered", "572800")
    assert right(q("date", "2013-05-24", also=["05/24/2013"]), "answered", "05/24/2013") and not right(q("date", "2013-05-24"), "answered", "2013-05-25")
    assert right(q("text", None), "absent", None) and not right(q("text", None), "answered", "7") and not right(q("text", "7"), "person", None)


def test_printed_forms_of_one_value():
    n = lambda gold, value: right(q("number", gold), "answered", value)
    for gold, value in (("13.00", "CA$13.00"), ("98.00", "L.E.98.00"), ("35.00", "₹.35.00"), ("871700.00", "871,700 IDR"), ("365000.00", "Rp365.000"), 
                        ("1000000", "10,00,000-"), ("710500", "710500 = 00"), ("8.10", "£8.10W"), ("18782.00", "approx. ₹ 18,782"), ("4326.09", "AU$ 4,326.09")):
        assert n(gold, value), value
    for gold, value in (("350000.00", "317.000"), ("630000", "6.30,000"), ("820000", "8.20.000"), ("40", "4.0HP"), ("820000", "₹ 20,000/-"), ("971.00", "Rs1,971.11"), ("281.00", "-281.00 AUD"), ("1.35", "135")):
        assert not n(gold, value), value
    d = lambda gold, value: right(q("date", gold), "answered", value)
    assert d("2018-02-07", "07 FEBRUARY 18") and d("2018-01-30", "TUE JANUARY 30,2018") and d("2024-01-26", "Friday, 26 Januari 2024") and d("2023-10-11", "110ct23")
    assert not d("2025-10-19", "190CT") and not d("2018-02-07", "08 FEBRUARY 18") and not d("2024-09-13", "02 Oct")
    t = lambda gold, value: right(q("text", gold), "answered", value)
    assert t("8240309651", "CRN8240309651") and t("09AABCJ9042R1ZV", "09AAB CJ9042R1ZV")
    assert not t("8987469545", "CRN8987169545") and not t("GTI/11552", "GTT/11552") and not t("CRT-18926", "SA-18926") and not t("142", "A142")


def test_gstin_check_digit():
    assert check_digit("27AAPFU0939F1ZV") and not check_digit("27AAPFU0939F1ZW")


def test_sides_are_fixed():
    assert half("uber") == half("uber") and {half(str(i)) for i in range(50)} == {"practice", "test"}


def test_saved_page_is_upright_and_has_no_camera_data(tmp_path):
    exif = Image.Exif()
    exif[274], exif[34853] = 6, {1: "N"}
    raw = BytesIO()
    Image.new("RGB", (400, 200), "white").save(raw, "JPEG", exif=exif)
    save(raw.getvalue(), tmp_path / "a.jpg")
    page = Image.open(tmp_path / "a.jpg")
    assert page.size == (200, 400) and not page.getexif()


def test_indian_pages_are_recognised():
    assert indian(dict(std_curr="INR")) and indian(dict(std_curr="USD", detail="Fare ₹ 240"))
    assert indian(dict(std_curr="", seller_name=["IndiGo"])) and indian(dict(std_curr="", departure="Delhi", arrival="Pune"))
    assert not indian(dict(std_curr="USD", seller_name=["Mumbai Grill"], seller_address="Goa Street, Boston"))
    assert not indian(dict(std_curr="", seller_name=["Olaf's Bar"])) and not indian(dict(std_curr="", departure="Delhi", arrival="London"))


def test_pages_read_by_eye():
    from sakshya.real import EYE, by_eye

    sides = {d: half(s) for d, s in EYE["sellers"].items()}
    assert all(sides[d] == "practice" for d in EYE["values"])
    known = next(d for d, v in EYE["values"].items() if "total" in v)
    asked = by_eye("tractors", known, {"total": None, "gstin": None})
    assert asked[0]["gold"] == EYE["values"][known]["total"] and all(q["split"] == "practice" and not q.get("unlabelled") for q in asked)
    test = by_eye("tractors", next(d for d, x in sides.items() if x == "test"), {"total": None})[0]
    assert test["split"] == "test" and test["unlabelled"] and "seller_unknown" not in test["meta"]
    assert by_eye("tractors", "nobody", {"total": None})[0]["meta"] == {"seller_unknown": True}


def test_a_value_may_carry_its_label_but_not_another_value():
    from sakshya.real import right

    q = lambda gold, kind: {"gold": gold, "kind": kind, "meta": {}}
    assert right(q("17538", "text"), "answered", "Inv. No.:17538") and right(q("2410562", "text"), "answered", "2410562 /")
    assert right(q("2024-02-22", "date"), "answered", "Feb 22nd 2024, 10:47 AM")
    assert not right(q("17538", "text"), "answered", "Inv. No.:17539") and not right(q("2024-02-22", "date"), "answered", "Feb 23rd 2024")
    assert not right(q("865000", "number"), "answered", "86500/-") and not right(q("6.46", "number"), "answered", "5.92")
    assert not right(q("17538", "text"), "answered", "T-17538")


def test_what_is_printed_around_a_value_does_not_count():
    r = lambda gold, kind, value: right(dict(gold=gold, kind=kind, meta={}), "answered", value)
    assert r("417.00", "number", "EGP 417.00") and r("350.50", "number", "LE350.50") and r("800000", "number", "800000-00") and r("39", "number", "39-HP")
    assert r("RDB19123", "text", "RDB19123 /Credit") and r("C67", "text", "C67 [Dine-in]")
    assert r("2023-05-24", "date", "Wednesday, May 24, 2023") and r("2025-06-27", "date", "Fri, 27 Jun, 2025") and r("2024-04-16", "date", "16-04-2024 / 03:58 PM")
    assert not r("1309", "number", "309.00 /DBT") and not r("765000", "number", "Rs. 7.65,000/-") and not r("GTI/29738", "text", "GTI/29739")
    assert not r("2023-02-27", "date", "Tuesday, February 28, 2023") and not r("954.00", "number", "754.00") and not r("50.00", "number", "0.0")


def test_page_is_turned_the_right_way_up(tmp_path, monkeypatch):
    from sakshya import ocr

    right_way = Image.new("RGB", (300, 400), "white")
    right_way.paste("black", (0, 0, 300, 40))  # a dark band marks the top

    def read(path):
        page = Image.open(path).convert("L")
        w, h = page.size
        dark = {side: page.getpixel(at) < 128 for side, at in dict(top=(w // 2, 9), bottom=(w // 2, h - 9), left=(9, h // 2)).items()}
        return [["written here", 0.97 if dark["top"] else 0.7, [0, 0, 90, 10] if dark["top"] or dark["bottom"] else [0, 0, 10, 90]]]

    monkeypatch.setattr(ocr, "read", read)
    for angle in (0, 90, 180, 270):
        page, lines = ocr.upright(right_way.rotate(angle, expand=True), tmp_path / "p.png")
        assert page.size == (300, 400) and lines[0][1] == 0.97 and Image.open(tmp_path / "p.png").getpixel((150, 9)) == (0, 0, 0), angle


def test_long_page_stays_wide_enough_to_read():
    assert shrink(Image.new("RGB", (1654, 21400))).width > 550
    assert shrink(Image.new("RGB", (3000, 4000))).size == (1950, 2600)
    assert shrink(Image.new("RGB", (700, 900))).size == (700, 900)


def test_date_followed_by_the_hour_in_hrs():
    assert day("18-Apr-2023 09:53:43 HRS") == day("2023-04-18") and day("2023-04-18")
    assert day("19-Apr-2023 09:53 HRS") != day("2023-04-18")


def test_date_followed_by_a_time_is_the_same_date():
    for a, b in (("06/14/2017", "06/14/2017 18:38:46"), ("17 Dec 2018", "17 Dec 2018 12:14 (GMT+7)"), ("05/22/2021", "05/22/2021 11:36 am")):
        assert alike(a, b)
    assert not alike("17 Dec 2018", "18 Dec 2018 12:14 (GMT+7)")
