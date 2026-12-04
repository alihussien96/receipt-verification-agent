"""Extraction prompt for the vision-language model.

The prompt asks for the surrounding text as well as the ID. Making the model
quote what it sees next to the number ("actual_text_from_image") before giving
the number ties its answer to text that is actually printed on the receipt.
"""

EXTRACTION_PROMPT = """You are a highly precise OCR tool. Extract the Transaction ID from the image.

CRITICAL RULES:
1. STRICTLY IGNORE 8-digit numbers, phone numbers, dates and monetary values.
2. Mobile-wallet receipts: the ID starts with "600" or "800" and is 12-15 digits long.
3. Paper remittance receipts: the 10-digit number next to the receipt-number label.
4. Wallet app screenshots: EXACTLY 9 digits, next to the transaction-number label.
   Look closely at blurry screen pixels (do not confuse 8 with 9, or 7 with 5).
5. Output ONLY a valid JSON object.

{
  "actual_text_from_image": "write the exact text next to the number",
  "extracted_id": "the numeric ID only"
}"""
