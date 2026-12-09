import importlib
import json
import unittest
from pathlib import Path


class ReturnComparisonTests(unittest.TestCase):
    def test_roundoff_passes_but_label_probability_and_id_changes_fail(self):
        self.assertTrue((Path(__file__).resolve().parents[1]/'tools/audit_low_engagement_return_v1.py').is_file(),'Portable return auditor missing')
        m=importlib.import_module('tools.audit_low_engagement_return_v1')
        a=json.dumps([{'sample_id':'a','prediction':1,'p':.1234567890123456}]).encode()
        b=json.dumps([{'sample_id':'a','prediction':1,'p':.1234567890123457}]).encode()
        self.assertLessEqual(m.compare_derived('fusion_predictions.json',a,b)['max_abs_numeric_difference'],1e-12)
        for c in [[{'sample_id':'a','prediction':0,'p':.1234567890123456}],
                  [{'sample_id':'b','prediction':1,'p':.1234567890123456}],
                  [{'sample_id':'a','prediction':1,'p':.12345}],
                  [{'sample_id':'a','prediction':True,'p':.1234567890123456}]]:
            with self.assertRaises(ValueError):m.compare_derived('fusion_predictions.json',a,json.dumps(c).encode())
        a=b'sample_id,average_p_low,average_low_prediction\r\na,0.1234567890123456,0\r\n'
        b=b'sample_id,average_p_low,average_low_prediction\na,0.1234567890123457,0\n'
        m.compare_derived('paired_cases.csv',a,b)
        with self.assertRaises(ValueError):m.compare_derived('paired_cases.csv',a,b.replace(b'\na,',b'\nb,'))
        with self.assertRaises(ValueError):m.compare_derived('paired_cases.csv',a,b.replace(b',0\n',b',1\n'))


if __name__=='__main__':unittest.main()
