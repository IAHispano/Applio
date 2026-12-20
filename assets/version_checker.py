import os

from packaging.version import InvalidVersion, Version
import httpx

from frontend.preferences import read_preferences


def load_local_version():
    return read_preferences()["version"]


def obtain_tag_name():
    if "APPLIO_OFFLINE" in os.environ:
        return None
    url = "https://api.github.com/repos/IAHispano/Applio/releases/latest"
    try:
        response = httpx.get(
            url, timeout=httpx.Timeout(5, connect=3), follow_redirects=True
        )
        response.raise_for_status()
        data = response.json()
        return data.get("tag_name") if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError) as error:
        print(f"Error obtaining online version: {error}")
        return None


def compare_version():
    local_version = load_local_version()
    online_version = obtain_tag_name()
    if not online_version:
        return "Online version could not be determined. Make sure you have an internet connection."
    try:
        local, online = Version(local_version), Version(online_version)
    except (InvalidVersion, TypeError):
        return "Could not compare release versions."
    if local < online:
        return f"Your local version {local_version} is older than the latest version {online_version}."
    if local > online:
        return f"Your local version {local_version} is newer than the latest release {online_version}."
    return f"Your local version {local_version} is the latest version."
