from pathlib import Path

# 1. Update api-adapter.js
p_js = Path(r"D:\MCI_IS_ISOLATED\stage18_r1_20261104\netlify_deploy\api-adapter.js")
content_js = p_js.read_text(encoding="utf-8")
old_js = "const banner=$('.neuro-banner span',view);if(banner)banner.textContent='Real FastAPI authorization with explicit patient grants. Metadata is not segmentation.';"
new_js = "const banner=$('.neuro-banner',view);if(banner)banner.remove();"
assert old_js in content_js, "Target not found in api-adapter.js"
content_js = content_js.replace(old_js, new_js)
p_js.write_text(content_js, encoding="utf-8")
print("api-adapter.js updated!")

# 2. Update index.html
p_html = Path(r"D:\MCI_IS_ISOLATED\stage18_r1_20261104\netlify_deploy\index.html")
content_html = p_html.read_text(encoding="utf-8")
old_html = """  <!-- Blue authorization banner -->
  <div class="neuro-banner" style="background:#EFF6FF;border-color:#BFDBFE;color:#1E40AF;margin-bottom:16px">
    <i data-icon="shield-check" data-size="16" style="color:#1D4ED8"></i>
    <span>Showing de-identified demo exams. Frontend role simulation — no external authorization service connected.</span>
  </div>"""

# Remove or hide it completely
new_html = ""
if old_html in content_html:
    content_html = content_html.replace(old_html, new_html)
    p_html.write_text(content_html, encoding="utf-8")
    print("index.html updated!")
else:
    # Try with CRLF
    old_html_crlf = old_html.replace("\n", "\r\n")
    if old_html_crlf in content_html:
        content_html = content_html.replace(old_html_crlf, new_html)
        p_html.write_text(content_html, encoding="utf-8")
        print("index.html updated with CRLF!")
    else:
        print("Warning: old_html not matched exactly in index.html, handled by api-adapter banner.remove()")
