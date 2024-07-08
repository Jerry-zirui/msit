import unittest
import os
import tempfile
import sys
sys.path.append(os.path.realpath("/root/workspace/3rd_parties/ait/ait/components/utils"))

from check import path_checker


class PathTest(unittest.TestCase):
    
    def setUp(self) -> None:
        self.fp = tempfile.NamedTemporaryFile()
        self.dp = tempfile.TemporaryDirectory()
        
        self.sl = "softlink"
        os.symlink(self.fp.name, self.sl)

        self.pc = path_checker.PathChecker()

    def test_exists(self):
        self.assertEqual(str(self.pc.exists().check(self.fp.name)), "pass")

    def test_not_exists(self):
        temp_name = "lsiwmcv"
        self.assertRegex(str(self.pc.exists().check(temp_name)), "No such file or directory")

    def test_is_file(self):
        self.assertEqual(str(self.pc.is_file().check(self.fp.name)), "pass")
    
    def test_not_file(self):
        self.assertRegex(str(self.pc.is_file().check(self.dp.name)), "Not a file")
    
    def test_is_dir(self):
        self.assertEqual(str(self.pc.is_dir().check(self.dp.name)), "pass")
    
    def test_not_dir(self):
        self.assertRegex(str(self.pc.is_dir().check(self.fp.name)), "Not a directory")

    def test_is_softlink(self):
        self.assertEqual(str(self.pc.is_softlink().check(self.sl)), "pass")

    def test_not_softlink(self):
        self.assertRegex(str(self.pc.is_softlink().check(self.fp.name)), "Not a soft link")

    def test_is_symlink(self):
        self.assertEqual(str(self.pc.is_symlink().check(self.sl)), "pass")
    
    def test_not_symlink(self):
        self.assertRegex(str(self.pc.is_symlink().check(self.fp.name)), "Not a symbolic link")
    
    def test_is_uid_matched(self):
        self.assertEqual(str(self.pc.is_uid_matched(os.getuid()).check(self.fp.name)), "pass")
    
    @unittest.skipIf(os.getuid() == 0, "root can be skipped")
    def test_uid_not_matched(self):
        self.assertRegex(str(self.pc.is_uid_matched(0).check(self.fp.name)), "User ID not matched")

    def test_is_gid_matched(self):
        self.assertEqual(str(self.pc.is_gid_matched(os.getgid()).check(self.fp.name)), "pass")
    
    @unittest.skipIf(os.getuid() == 0, "root can be skipped")
    def test_gid_not_matched(self):
        os.chown(self.fp.name, 1, 1)
        self.assertRegex(str(self.pc.is_gid_matched(0).check(self.fp.name)), "Group ID not matched")

    def test_readable_to_others(self):
        with tempfile.NamedTemporaryFile() as fp:
            os.chmod(fp.name, 0o777)
            self.assertEqual(str(self.pc.is_not_readable_to_others().check(fp.name)), "File is readable to others")

    def test_not_readable_to_others(self):
        self.assertEqual(str(self.pc.is_not_readable_to_others().check(self.fp.name)), "pass")
    
    def test_writable_to_others(self):
        with tempfile.NamedTemporaryFile() as fp:
            os.chmod(fp.name, 0o777)
            self.assertEqual(str(self.pc.is_not_writable_to_others().check(fp.name)), "File is writable to others")
    
    def test_not_writable_to_others(self):
        self.assertEqual(str(self.pc.is_not_writable_to_others().check(self.fp.name)), "pass")

    def test_executable_to_others(self):
        with tempfile.NamedTemporaryFile() as fp:
            os.chmod(fp.name, 0o777)
            self.assertEqual(str(self.pc.is_not_executable_to_others().check(fp.name)), "File is executable to others")

    def test_not_executable_to_others(self):
        self.assertEqual(str(self.pc.is_not_executable_to_others().check(self.fp.name)), "pass")

    def test_higher_perm(self):
        self.assertEqual(str(self.pc.check_perm(0o777).check(self.fp.name)), "pass")
    
    def test_lower_perm(self):
        self.assertRegex(str(self.pc.check_perm(0o000).check(self.fp.name)), "should not have")

    def test_invalid_perm(self):
        self.assertRaises(ValueError, self.pc.check_perm(-1).check, self.fp.name)

    def test_smaller_size(self):
        self.assertEqual(str(self.pc.check_size(2048).check(self.fp.name)), "pass")
    
    def test_larger_size(self):
        self.assertRegex(str(self.pc.check_size(0).check(self.dp.name)), "File size larger than expected")

    def test_right_extension(self):
        self.assertEqual(str(self.pc.check_extensions("").check(self.fp.name)), "pass")

    def test_right_extension(self):
        self.assertRegex(str(self.pc.check_extensions(".bin").check(self.fp.name)), "Wrong file suffix")

    def test_file_name_too_long(self):
        self.assertRegex(str(self.pc.check("s" * 256)), "File name too long")
    
    def test_file_name_too_long_raise(self):
        with self.assertRaises(OSError) as cm:
            self.pc.check("s" * 256, True)
        
        self.assertEqual(cm.exception.errno, 36)
        self.assertEqual(cm.exception.strerror, "File name too long")

    def test_file_not_found(self):
        self.assertRegex(str(self.pc.check("s" * 240)), "No such file or directory")
    
    def test_file_not_found_raise(self):
        with self.assertRaises(FileNotFoundError) as cm:
            self.pc.check("s" * 240, True)
        
        self.assertEqual(cm.exception.errno, 2)
        self.assertEqual(cm.exception.strerror, "No such file or directory")

    @unittest.skipIf(os.getuid() == 0, "root can be skipped")
    def test_no_perm(self):
        self.assertRegex(str(self.pc.check("/root/a")), "Permission denied")
    
    @unittest.skipIf(os.getuid() == 0, "root can be skipped")
    def test_no_perm_raise(self):
        with self.assertRaises(PermissionError) as cm:
            self.pc.check("/root/a", True)
        
        self.assertEqual(cm.exception.errno, 13)
        self.assertEqual(cm.exception.strerror, "Permission denied")
    
    def test_error_type(self):
        self.assertRegex(str(self.pc.check(2)), "TypeError")
    
    def test_error_type_raise(self):
        with self.assertRaises(TypeError):
            self.pc.check(2, True)

    def tearDown(self) -> None:
        os.unlink(self.sl)
        self.fp.close()
        self.dp.cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)