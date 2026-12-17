"""Check the matrix's bounded storage request against the live group scratch quota."""
import re

def free_gb(text,name='GROUP_SCRATCH'):
    text=re.sub(r'\x1b\[[0-9;]*m','',text)
    line=next(line for line in text.splitlines() if line.strip().startswith(name+' '))
    m=re.search(r'\|\s*([\d.]+)([KMGT]B)\s*/\s*([\d.]+)([KMGT]B)',line)
    assert m, 'Could not read quota'
    scale={'KB':1e-6,'MB':1e-3,'GB':1,'TB':1000}
    return float(m[3])*scale[m[4]]-float(m[1])*scale[m[2]]
