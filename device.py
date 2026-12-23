"""Local hardware selection shared by the live receiver and survey."""
import os


def device_args():
    serial = os.environ.get("USRP_SERIAL", "").strip()
    if serial and not serial.isalnum():
        raise ValueError("USRP_SERIAL must be an alphanumeric device serial")
    return "type=b200" + (",serial=" + serial if serial else "")
