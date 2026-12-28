import base64
import io
import json

from fastapi.testclient import TestClient
from PIL import Image

import app
from sakshya import packet_trial


def test_export_has_all_examples_and_no_external_assets():
    from sakshya.packet_export import build

    html = build()
    assert all(s not in html for s in ("src=", "href=", "url(", '<form ', "type=\"file\""))
    data = html.split('<script id="saved-packets" type="application/json">', 1)[1].split("</script>", 1)[0]
    examples = json.loads(data)
    assert list(examples) == list(packet_trial.CASES)
    for name in packet_trial.CASES:
        assert examples[name] == app.packet_example(name)
        assert f'data-case="{name}"' in html


def test_saved_packet_examples_have_consistent_links_and_evidence():
    client = TestClient(app.app)
    assert client.get("/web/packet.html").status_code == 200
    assert client.get("/web/packet.js").status_code == 200
    for case in packet_trial.CASES:
        response = client.get("/packet/examples/" + case)
        assert response.status_code == 200
        body = response.json()
        result = body["result"]
        assert result["status"] == ("consistent" if case == "match" else "conflict")
        assert result["authenticity"] == "not_assessed"
        assert len(body["documents"]) == 3
        changes = packet_trial.CASES[case]
        expected = [
            dict(invoice_number="INV-7351", purchase_order_number="PO-8429", grand_total="12500.00", currency="INR"),
            dict(purchase_order_number=changes.get("order", "PO-8429"), grand_total="12500.00", currency="INR"),
            dict(document_number="RCT-6345", invoice_number=changes.get("receipt", "INV-7351"),
                 amount_paid=changes.get("payment", "12500.00"), currency="INR"),
        ]
        assert sum(len(d["fields"]) for d in result["documents"]) == 11
        assert [{f["name"]: f["answer"] for f in d["fields"]} for d in result["documents"]] == expected
        for page, doc in zip(body["documents"], result["documents"], strict=True):
            assert page["role"] == doc["role"]
            mime, encoded = page["image"].split(",", 1)
            assert mime == "data:image/png;base64"
            image = Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)))
            image.load()
            for field in doc["fields"]:
                assert field["evidence"]["page"] == 1
                x, y, right, bottom = field["evidence"]["evidence"][0]
                assert 0 <= x < right <= image.width and 0 <= y < bottom <= image.height
    assert client.get("/packet/examples/unknown").status_code == 404
    assert client.post("/packet", json={"documents": [{"role": "invoice", "image": "a"}]}).status_code == 409
