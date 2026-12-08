"""Creates qr_repo.png for the cover page. Usage: python make_qr.py https://github.com/<user>/<repo>"""
import sys
import qrcode

url = sys.argv[1] if len(sys.argv) > 1 else "https://github.com/manik3160/dmv-crowd-safety"
img = qrcode.make(url, box_size=10, border=2)
img.save("qr_repo.png")
print("Saved qr_repo.png for", url)
