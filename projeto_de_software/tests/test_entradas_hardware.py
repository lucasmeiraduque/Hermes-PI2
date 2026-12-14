import unittest

from gps_serial import GPSFix, parse_nmea
from camera_stream import camera_source


class EntradasHardwareTests(unittest.TestCase):
    def test_parse_gga_com_hdop(self):
        line = "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47"
        fix = parse_nmea(line, received_at=12.5)
        self.assertIsInstance(fix, GPSFix)
        self.assertAlmostEqual(fix.lat, 48.1173, places=4)
        self.assertAlmostEqual(fix.lon, 11.516666, places=4)
        self.assertAlmostEqual(fix.precisao_m, 4.5)
        self.assertEqual(fix.timestamp_s, 12.5)

    def test_ignora_checksum_invalido_e_fix_invalido(self):
        self.assertIsNone(parse_nmea("$GPGGA,123519,4807.038,N,01131.000,E,0,00,99.9,,,,,,*00"))
        self.assertIsNone(parse_nmea("$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,,,,,,*00"))

    def test_parse_rmc_e_camera_source(self):
        line = "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A"
        fix = parse_nmea(line, received_at=3.)
        self.assertIsNotNone(fix)
        self.assertEqual(camera_source("0"), 0)
        self.assertEqual(camera_source("rtsp://camera/live"), "rtsp://camera/live")


if __name__ == "__main__":
    unittest.main()
