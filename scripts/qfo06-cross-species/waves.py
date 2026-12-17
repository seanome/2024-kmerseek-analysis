"""Partition targets into four reproducible, disjoint controller waves."""
import copy
import json
import sys
from pathlib import Path


def split(plan, number):
    assert number in range(4)
    total=sum(t['fasta_bytes'] for t in plan['targets'])
    loads=[0]*4
    assignments={}
    for t in sorted(plan['targets'],key=lambda t:(-t['fasta_bytes'],t['label'])):
        wave=min(range(4),key=lambda i:(loads[i],i))
        assignments[t['label']]=wave
        loads[wave]+=t['fasta_bytes']*(total-t['fasta_bytes'])
    result=copy.deepcopy(plan)
    result['targets']=[t for t in plan['targets'] if assignments[t['label']]==number]
    result['pairs']=[p for p in plan['pairs'] if assignments[p['target']]==number]
    result['wave']=number
    result['summary_dir']=str(Path(plan['root'])/'waves'/str(number))
    assert result['targets'] and result['pairs']
    return result


def freeze(old,new):
    for key in ('code_sha','settings','registry_sha256','image','smoke','pilot_validation_sha256'):
        assert old[key]==new[key],f'Cannot resume with changed {key}'
    def inputs(plan):
        return {t['label']:(t['fasta_sha256'],t['annotation_sha256']) for t in plan['targets']}
    assert inputs(old)==inputs(new),'Cannot resume after FASTA or Pfam truth changes'


if __name__=='__main__':
    root=Path(sys.argv[1]);number=int(sys.argv[2])
    new=json.loads((root/'plan.next.json').read_text())
    if (root/'plan.json').exists():freeze(json.loads((root/'plan.json').read_text()),new)
    (root/'plan.next.json').replace(root/'plan.json')
    plan=new if new['smoke'] else split(new,number)
    launch=Path(plan.get('summary_dir',root));launch.mkdir(parents=True,exist_ok=True)
    (launch/'wave-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    r=plan['resource_summary']
    (launch/'slots.config').write_text('process {\n withName: runSmallPair { maxForks = %d }\n withName: runLargePair { maxForks = %d }\n}\n'%(r['small_slots'],r['large_slots']))
