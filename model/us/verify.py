"""Check the Smithsonian stems against a second public copy of the 2008 test."""
import subprocess
from prepare import fetch, key, old
pdf = fetch('100.pdf', 'https://usahello.org/wp-content/uploads/2020/12/Chinese-English-100-civics-test-questions-1.pdf',
            'd1bcb94876959c849a78579da2742a230e67cf833cf07af542ab3860889014db')
text = key(subprocess.check_output(['pdftotext', '-layout', pdf, '-']).decode())
assert len(old)==100 and all(key(q) in text for q in old.values())
print('All 100 normalized questions matched.')
