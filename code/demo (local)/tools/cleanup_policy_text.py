from pathlib import Path

p_js = Path(r"D:\MCI_IS_ISOLATED\stage18_r1_20261104\netlify_deploy\api-adapter.js")
content_js = p_js.read_text(encoding="utf-8")

# 1. Update permission settings display
old_perm = "{id:'P-01',name:'View clinical records',staff:'Explicit grant',neuro:'Explicit grant',analyst:'Denied',admin:'Denied'},{id:'P-02',name:'Review clinical assessments',staff:'Denied',neuro:'Explicit grant'"
new_perm = "{id:'P-01',name:'View clinical records',staff:'Active Account',neuro:'Active Account',analyst:'Denied',admin:'Denied'},{id:'P-02',name:'Review clinical assessments',staff:'Denied',neuro:'Active Account'"
if old_perm in content_js:
    content_js = content_js.replace(old_perm, new_perm)

# 2. Update subtitle prompt
old_sub = "sub.textContent='Select an explicitly authorized patient. No patient values are displayed before selection.';"
new_sub = "sub.textContent='Select a patient to view clinical details and MRI records.';"
if old_sub in content_js:
    content_js = content_js.replace(old_sub, new_sub)

p_js.write_text(content_js, encoding="utf-8")
print("Cleaned up permission texts in api-adapter.js!")
