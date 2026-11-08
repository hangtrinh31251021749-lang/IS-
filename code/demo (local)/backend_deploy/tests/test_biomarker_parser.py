"""Standalone parser tests; no MRI, license, DB, or external data required."""
from pathlib import Path
import importlib.util
import pytest

script = Path(__file__).resolve().parents[1] / 'app' / 'biomarker_parser.py'
spec = importlib.util.spec_from_file_location('biomarker_parser', script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def file(tmp_path, name, content):
    f = tmp_path / 'stats' / name
    f.parent.mkdir(exist_ok=True)
    f.write_text(content, encoding='utf-8')
    return f


ASEG = '''# Measure EstimatedTotalIntraCranialVol, eTIV, Estimated Total Intracranial Volume, 1200000.5, mm^3
# ColHeaders Index SegId NVoxels Volume_mm3 StructName normMean
1 17 4468 4409.9 Left-Hippocampus 78.1
2 53 4588 4537.1 Right-Hippocampus 76.0
3 4 5000 5100.2 Left-Lateral-Ventricle 70.0
4 43 6000 6150.3 Right-Lateral-Ventricle 70.0
'''
APARC_L = '''# Measure Cortex, MeanThickness, Mean Thickness, 2.53, mm
# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd
entorhinal 100 300 1100 3.12 0.4
'''
APARC_R = '''# Measure Cortex, MeanThickness, Mean Thickness, 2.62, mm
# ColHeaders StructName NumVert SurfArea GrayVol ThickAvg ThickStd
entorhinal 120 320 1150 3.25 0.5
'''


def bundle(tmp_path, aseg=ASEG, left=APARC_L, right=APARC_R):
    file(tmp_path, 'aseg.stats', aseg)
    file(tmp_path, 'lh.aparc.stats', left)
    file(tmp_path, 'rh.aparc.stats', right)
    return tmp_path


def test_basic_values(tmp_path):
    data = module.extract_biomarkers(bundle(tmp_path))
    b = data['biomarkers']
    assert b['left_hippocampus_volume_mm3'] == 4409.9
    assert b['right_hippocampus_volume_mm3'] == 4537.1
    assert b['bilateral_hippocampus_volume_mm3'] == pytest.approx(8947.0)


def test_ventricle_etiv(tmp_path):
    b = module.extract_biomarkers(bundle(tmp_path))['biomarkers']
    assert b['left_lateral_ventricle_volume_mm3'] == 5100.2
    assert b['right_lateral_ventricle_volume_mm3'] == 6150.3
    assert b['estimated_intracranial_volume_mm3'] == 1200000.5


def test_thickness(tmp_path):
    b = module.extract_biomarkers(bundle(tmp_path))['biomarkers']
    assert b['left_cortex_mean_thickness_mm'] == 2.53
    assert b['right_cortex_mean_thickness_mm'] == 2.62
    assert b['left_entorhinal_thickness_mm'] == 3.12
    assert b['right_entorhinal_thickness_mm'] == 3.25


def test_provenance_no_patient_link(tmp_path):
    d = module.extract_biomarkers(bundle(tmp_path))
    assert d['patient_id'] is None
    assert d['clinical_use'] is False
    assert d['segmentation_run_in_this_project'] is False
    assert len(d['provenance']['aseg.stats']['sha256']) == 64


def test_missing_optional_yields_null(tmp_path):
    a = ASEG.replace(ASEG.splitlines()[0] + '\n', '')
    b = module.extract_biomarkers(bundle(tmp_path, aseg=a, left=APARC_L.replace(APARC_L.splitlines()[0]+'\n','')))['biomarkers']
    assert b['estimated_intracranial_volume_mm3'] is None
    assert b['left_cortex_mean_thickness_mm'] is None


def test_missing_required_hippo_fails(tmp_path):
    a = '\n'.join(line for line in ASEG.splitlines() if 'Right-Hippocampus' not in line) + '\n'
    with pytest.raises(module.StatsParseError, match='Right-Hippocampus'):
        module.extract_biomarkers(bundle(tmp_path, aseg=a))


def test_missing_file_fails(tmp_path):
    file(tmp_path,'aseg.stats',ASEG)
    with pytest.raises(module.StatsParseError,match='Cannot read'):
        module.extract_biomarkers(tmp_path)


def test_bad_numeric_fails(tmp_path):
    a = ASEG.replace('4409.9 Left-Hippocampus', 'oops Left-Hippocampus')
    with pytest.raises(module.StatsParseError, match='invalid number'):
        module.extract_biomarkers(bundle(tmp_path, aseg=a))


def test_wrong_row_column_count_fails(tmp_path):
    a = ASEG.replace('4468 4409.9 Left-Hippocampus 78.1','4468 4409.9 Left-Hippocampus')
    with pytest.raises(module.StatsParseError, match='expected 6 columns'):
        module.extract_biomarkers(bundle(tmp_path, aseg=a))


def test_reordered_headers_parses_by_name(tmp_path):
    a = '''# ColHeaders StructName NVoxels Volume_mm3
Left-Hippocampus 4468 4409.9
Right-Hippocampus 4588 4537.1
'''
    b = module.extract_biomarkers(bundle(tmp_path, aseg=a))['biomarkers']
    assert b['left_hippocampus_volume_mm3'] == 4409.9
    assert b['right_hippocampus_volume_mm3'] == 4537.1


def test_duplicate_structure_fails(tmp_path):
    a = ASEG + '5 17 4468 4409.9 Left-Hippocampus 78.1\n'
    with pytest.raises(module.StatsParseError,match='repeated structure'):
        module.extract_biomarkers(bundle(tmp_path, aseg=a))


def test_fallback_tablecol_headers(tmp_path):
    a = '''# TableCol 1 ColHeader StructName
# TableCol 2 ColHeader NVoxels
# TableCol 3 ColHeader Volume_mm3
Left-Hippocampus 4468 4409.9
Right-Hippocampus 4588 4537.1
'''
    b = module.extract_biomarkers(bundle(tmp_path, aseg=a))['biomarkers']
    assert b['left_hippocampus_volume_mm3'] == 4409.9


def test_nonfinite_value_rejected(tmp_path):
    a = ASEG.replace('4409.9 Left-Hippocampus','nan Left-Hippocampus')
    with pytest.raises(module.StatsParseError,match='non-finite'):
        module.extract_biomarkers(bundle(tmp_path, aseg=a))
