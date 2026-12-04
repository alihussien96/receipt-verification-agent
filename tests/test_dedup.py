from agent.dedup import ReceiptLedger


def test_new_then_exact_duplicate(tmp_path):
    ledger = ReceiptLedger(str(tmp_path / "r.db"))
    assert ledger.check_and_record("600123456789", user_id=1, message_id=10) is None
    dup = ledger.check_and_record("600123456789", user_id=2, message_id=20)
    assert dup is not None and dup.exact and dup.user_id == 1 and dup.message_id == 10


def test_fuzzy_off_by_default(tmp_path):
    ledger = ReceiptLedger(str(tmp_path / "r.db"))
    ledger.check_and_record("482193746", user_id=1)
    assert ledger.check_and_record("482193748", user_id=2) is None


def test_fuzzy_catches_one_digit_misread(tmp_path):
    ledger = ReceiptLedger(str(tmp_path / "r.db"), fuzzy_threshold=0.88)
    ledger.check_and_record("482193746", user_id=1)
    dup = ledger.check_and_record("482193748", user_id=2)
    assert dup is not None and not dup.exact and dup.trans_id == "482193746"


def test_fuzzy_ignores_different_lengths(tmp_path):
    ledger = ReceiptLedger(str(tmp_path / "r.db"), fuzzy_threshold=0.88)
    ledger.check_and_record("4821937465", user_id=1)
    assert ledger.check_and_record("482193746", user_id=2) is None
