from service.validation import extract_transaction_id, is_valid_id


def test_json_field_is_preferred():
    out = '{"actual_text_from_image": "Txn 600123456789", "extracted_id": "600123456789"}'
    assert extract_transaction_id(out) == "600123456789"


def test_phone_number_is_rejected():
    assert not is_valid_id("0912345678")
    assert extract_transaction_id('{"extracted_id": "0912345678"}') is None


def test_falls_back_to_numbers_in_text_when_json_is_wrong():
    out = 'Amount 50000. {"extracted_id": "50000"} Receipt # 4821937465'
    assert extract_transaction_id(out) == "4821937465"


def test_arabic_indic_digits_are_normalised():
    assert extract_transaction_id('{"extracted_id": "٤٨٢١٩٣٧٤٦"}') == "482193746"


def test_long_wallet_id_needs_prefix():
    assert is_valid_id("800123456789012")
    assert not is_valid_id("700123456789012")


def test_no_json_no_valid_number():
    assert extract_transaction_id("I could not read this image.") is None
