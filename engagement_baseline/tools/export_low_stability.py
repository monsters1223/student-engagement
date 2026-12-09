"""Export exact three-seed evidence inventory and a per-file manifest."""
import argparse
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.analyze_low_stability import DATA_OUTPUTS,PLOT_OUTPUTS,reference_archive,pilot
from cmose_training_io import save_json_atomic
from tools.summarize_emoe_pilot import require,export_archive

MEMBERS=set((*DATA_OUTPUTS,*PLOT_OUTPUTS,'seed42.zip','seed43.zip','seed44.zip','archive_manifest.json'))


def export(output,archive,smoke):
    result=pilot.read_json(output/'stability.json')
    require(result['smoke'] is smoke and result['reference_only'] is False,'Cannot export incomplete/reference-only analysis')
    shutil.copyfile(reference_archive(),output/'seed42.zip')
    files={n:pilot.sha256(output/n) for n in sorted(MEMBERS-{'archive_manifest.json'})}
    manifest=dict(version=result['version'],smoke=smoke,files_sha256=files,analysis_source_sha256=result['analysis_source_sha256'])
    save_json_atomic(output/'archive_manifest.json',manifest)
    export_archive(output,archive,{**files,'archive_manifest.json':pilot.sha256(output/'archive_manifest.json')})
    print('Exported',archive,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args();export(a.output,a.archive,a.smoke)
