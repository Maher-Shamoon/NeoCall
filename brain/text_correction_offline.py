# brain/text_correction_offline.py
from spellchecker import SpellChecker
from rapidfuzz import process


# Known proper nouns that ASR often mishears
KNOWN_WORDS = ["NeoCall", "Islamabad", "Centaurus", "Dr. Ayesha Khan"]

spell = SpellChecker(distance=1)  # edit distance 1

def correct_transcription(text: str) -> str:
    """
    Correct ASR text using spellchecker + proper noun fuzzy matching
    """
    words = text.split()
    corrected_words = []

    for word in words:
        # Fuzzy match for proper nouns
        result = process.extractOne(
            query=word,
            choices=KNOWN_WORDS,
            score_cutoff=80  # only accept matches >= 80%
        )

        if result:
            match = result[0]  # extractOne returns (match, score, index)
            corrected_words.append(match)
        else:
            # Spell check for normal words
            corrected_words.append(spell.correction(word) or word)

    # Join back
    corrected_text = " ".join(corrected_words)

    # Capitalize first letter
    if corrected_text:
        corrected_text = corrected_text[0].upper() + corrected_text[1:]

    return corrected_text



spell = SpellChecker(distance=1)

def fast_correct(text):
    return " ".join([spell.correction(w) or w for w in text.split()])