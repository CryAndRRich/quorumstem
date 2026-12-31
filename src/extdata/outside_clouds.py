"""Selects and downloads the additional training clouds: single conifers without whorl labels from SYSSIFOSS (with
intensity and returns, some scanned with the same drone scanner model as the NO trees) and from FOR-species20K (without
intensity and returns). A cloud is described by (name, url, zip entry, information)."""
import io
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from common import log
from config import EXT
from remote_zip import UA, directory, member

SYSSIFOSS_URL = "https://download.pangaea.de/dataset/942856/files/{}.zip"
SPECIES_URL = "https://zenodo.org/api/records/13255198/files/{}/content"


def syssifoss(rng):
    """Return the spruces and pines of the 12 SYSSIFOSS plots, with at most EXT['sys_off'] randomly chosen drone scans
    from the leaf-off season. `ground` is the zip entry of the text file with the ground elevation."""
    clouds = []
    for plot in EXT["sys_plots"]:
        url = SYSSIFOSS_URL.format(plot)
        entries, trees = directory(url), {}
        for name in entries:
            parts = name.split("/")
            if "single_trees" in parts and len(parts) > parts.index("single_trees") + 2:
                tree = parts[parts.index("single_trees") + 1]
                if tree.split("_")[0] in EXT["sys_species"]:
                    trees.setdefault(tree, []).append(name)
        for tree, names in sorted(trees.items()):
            general = entries[next(name for name in names if name.endswith("_general.txt"))]
            for name in sorted(name for name in names if name.endswith(".laz")):
                platform = name.rsplit("_", 1)[1][:-4]
                if platform in EXT["sys_platforms"]:
                    clouds.append((f"s_{Path(name).stem}", url, entries[name], {
                        "dataset": "SYSSIFOSS", "genus": "Picea" if tree.startswith("PicAbi") else "Pinus",
                        "platform": platform, "pair": tree, "radio": True, "ground": general}))
        log(f"SYSSIFOSS {plot}: {len(trees)} Picea / Pinus trees, {len(clouds)} clouds so far")
    leaf_off = [place for place, cloud in enumerate(clouds) if cloud[3]["platform"] == "ULS-off"]
    over = set(rng.permutation(leaf_off)[EXT["sys_off"]:].tolist()) if len(leaf_off) > EXT["sys_off"] else set()
    return [cloud for place, cloud in enumerate(clouds) if place not in over]


def forspecies(rng):
    """Return spruces and pines of FOR-species20K with a height in EXT['height']: up to EXT['f_uls'] drone scans, with
    the Norwegian ones first, and EXT['f_tls'] random scans from the ground. Its copies of SYSSIFOSS trees are left out,
    because the originals also have intensity."""
    request = urllib.request.Request(SPECIES_URL.format("tree_metadata_dev.csv"), headers=UA)
    with urllib.request.urlopen(request, timeout=300) as reply:
        table = pd.read_csv(io.BytesIO(reply.read()))
    table = table[table["genus"].isin(["Picea", "Pinus"]) & ~table["dataset"].str.startswith("Weiser")
                  & table["tree_H"].between(*EXT["height"])].reset_index(drop=True)
    drone = table[table["data_type"] == "ULS"]
    drone = drone.iloc[np.lexsort((rng.random(len(drone)), drone["dataset"] != "FORinstance_NIBIO"))][:EXT["f_uls"]]
    ground = table[table["data_type"] != "ULS"]
    ground = ground.iloc[rng.permutation(len(ground))[:EXT["f_tls"]]]
    url, entries = SPECIES_URL.format("dev.zip"), {}
    for name, entry in directory(url).items():
        if name.endswith(".laz") and "train.zip" not in name:
            entries.setdefault(Path(name).stem, entry)
    clouds = []
    for _, tree in pd.concat([drone, ground]).iterrows():
        stem = Path(str(tree["filename"])).stem  # the metadata lists .las files
        if stem in entries:
            clouds.append((f"f_{stem}", url, entries[stem], {
                "dataset": str(tree["dataset"]), "genus": str(tree["genus"]), "platform": str(tree["data_type"]),
                "pair": "", "radio": False, "ground": None}))
    log(f"FOR-species20K: {len(table)} Picea / Pinus clouds outside SYSSIFOSS in {EXT['height']} m; picked "
        f"{len(drone)} from drones + {len(ground)} from the ground, {len(clouds)} found in dev.zip")
    return clouds


def outside_clouds():
    """Return the clouds of both data sets. The order is always the same, because the position of a cloud is the random
    seed of its frame."""
    rng = np.random.default_rng(EXT["seed"])
    return syssifoss(rng), forspecies(rng)


def have(path, size):
    """Check whether a file has already been downloaded completely."""
    return path.exists() and path.stat().st_size == size


def fetch(clouds, raw):
    """Download clouds of one archive to the folder raw, one request per cloud."""
    for count, (name, url, entry, _) in enumerate(clouds, 1):
        path = raw / f"{name}.laz"
        if not have(path, entry[2]):
            path.write_bytes(member(url, entry))
        if count % 100 == 0 or count == len(clouds):
            log(f"{name[:2]} clouds on disk: {count}/{len(clouds)}")


def ground_elevation(url, entry):
    """Return the ground elevation of a SYSSIFOSS tree (m), which is the first height in its text file."""
    return float(pd.read_csv(io.BytesIO(member(url, entry)), sep="\t")["Height [m]"].iloc[0])


def read_full(reply, size):
    data = bytearray()
    while len(data) < size:
        chunk = reply.read(min(size - len(data), 1 << 22))
        assert chunk, "stream ended early"
        data += chunk
    return bytes(data)


def stream(clouds, raw):
    """Download many clouds of one zip file with as few requests as possible, because Zenodo limits their number. After
    an interruption the download continues with the next missing cloud."""
    todo = [(entry, raw / f"{name}.laz") for name, _, entry, _ in clouds]
    todo = sorted((item for item in todo if not have(item[1], item[0][2])), key=lambda item: item[0][3])
    done, restarts = 0, 0
    while done < len(todo):
        url, start = clouds[0][1], todo[done][0][3]
        end = todo[-1][0][3] + todo[-1][0][1] + 30 + 2 * 65535
        try:
            request = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=300) as reply:
                position = start
                while done < len(todo):
                    (method, packed, size, offset), path = todo[done]
                    while position < offset:
                        position += len(read_full(reply, min(offset - position, 1 << 24)))
                    head = read_full(reply, 30)
                    assert head[:4] == b"PK\x03\x04", "corrupt local header"
                    skip = int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
                    read_full(reply, skip)
                    data = read_full(reply, packed)
                    position = offset + 30 + skip + packed
                    data = data if method == 0 else zlib.decompress(data, -15)
                    assert method in (0, 8) and len(data) == size, f"member method {method}, {len(data)} bytes"
                    path.write_bytes(data)
                    done += 1
        except (OSError, AssertionError) as error:
            restarts += 1
            assert restarts <= EXT["restarts"], f"{url}: stream failed {restarts} times ({error})"
            log(f"stream broken at cloud {done}/{len(todo)} ({error}); going on")
            time.sleep(10 * restarts)
