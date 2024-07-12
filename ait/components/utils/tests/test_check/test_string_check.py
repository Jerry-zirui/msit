import unittest
import os
import sys
sys.path.append("/root/workspace/tools/msit/ait/components/utils")

from check import string_checker


class TestStringChecker(unittest.TestCase):

    def setUp(self):
        self.sc = string_checker.StringChecker()
    
    def test_name_too_long(self):
        err_msg = "File name too long"

        INVALID_PATH = ["s/" * 2048, 's' * 256]
        for path in INVALID_PATH:
            with self.subTest(path=path):
                res_msg = str(string_checker.StringChecker().is_file_name_too_long().check(path))
                self.assertEqual(res_msg, err_msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)