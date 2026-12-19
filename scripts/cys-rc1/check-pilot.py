"""Require all five pilot searches and at least one finite E-value in each."""
import csv
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
for k in (12, 16, 20, 24, 28):
    path = root / ('phylum.Cnidaria.cys2.k%s.hits.csv' % k)
    with path.open() as handle:
        rows = csv.DictReader(handle)
        if 'region_evalue' not in rows.fieldnames:
            raise SystemExit('Missing region_evalue in %s' % path)
        found = False
        for row in rows:
            try:
                value = float(row['region_evalue'])
            except (ValueError, TypeError):
                continue
            if math.isfinite(value) and value >= 0:
                found = True
                break
        if not found:
            raise SystemExit('No finite region E-value in %s' % path)
print('All five pilot settings produced finite region E-values.')
