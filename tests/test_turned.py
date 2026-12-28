import pytest

pytest.importorskip("fastapi")
from PIL import Image

from app import unquarter


def test_a_box_found_on_a_turned_page_goes_back_to_where_it_was():
    page = Image.new("L", (300, 200))
    page.paste(255, (40, 20, 90, 50))
    for angle in (0, 90, 180, 270):
        turned = page.rotate(angle, expand=True) if angle else page
        assert list(unquarter(list(turned.getbbox()), angle, page.size)) == [40, 20, 90, 50], angle
