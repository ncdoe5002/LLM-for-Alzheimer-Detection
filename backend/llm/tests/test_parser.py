"""
Simple test script to check the parser functions.
"""

from src.parser import parse_cha_text


def test_parser():
    sample_text = """@ID:	eng|DementiaBank|PAR|70;|female|Dementia||Participant||20|
*INV:	tell me what you see in the picture .
*PAR:	well &um there's a mother washing (.) dishes .
*PAR:	the boy is stealing cookies &=laughs .
"""
    # Test with specifiers preserved
    speech, label, mmse = parse_cha_text(sample_text, preserve_specifiers=True)
    
    assert label == "Dementia"
    assert mmse == 20
    assert "tell me" not in speech  # Investigator line removed
    assert "&um" in speech          # Specifier preserved
    assert "(.)" in speech         # Pause preserved
    assert "&=laughs" in speech    # Specifier preserved
    
    print("Parser tests passed successfully!")


if __name__ == "__main__":
    test_parser()
