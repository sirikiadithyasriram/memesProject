import meme_classifier
from pathlib import Path
print('module file:', meme_classifier.__file__)
text = Path(meme_classifier.__file__).read_text().splitlines()
for i in range(340, 381):
    print(i, text[i-1])
