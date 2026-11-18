"""Preserve existing run signatures across the audited, import-only source move."""
from pathlib import Path

from .storage import digest_file

PACKAGE_ROOT = Path(__file__).resolve().parent

# Exact new bytes -> pre-layout identity for this one move. Each pair was
# checked against the source before moving files: only imports changed. Any
# later edit has a different hash; it keeps the normal content identity.
_LAYOUT_MOVE = {
    'inference/worker.py': (
        '24c38a2688f5bd9868f47fb0cd36e314d72c5367743e59b4a0e309a07b04eb99',
        '443e74811f46bbd50887199092a1ed3528a2e10c21fd50f8d55d51e79ea6c572'),
    'inference/adapters/arc4.py': (
        'eb9665b1808fc8d6b7e0a9176abd7f2634951b1cb08db82c3f1e35a47be841fd',
        '4d392ff2d57f4cad7b1c8f9b22ed277f7e48f0157358e301be46540451d82707'),
    'inference/adapters/arrow.py': (
        'dc28779c9a7a3585fa8ed9bac7238c2d9b7d059ffc6abc283db5f8938404bc28',
        'b36cc93d9801797f9b6ef140489f743b4204ff79149ce324da9e27593cddcaa9'),
    'inference/adapters/base.py': (
        '2f622799c86a1e23eb90cda5ad1ddc48bcda175c3ad0af739ad0101520de9152',
        '628f4f96fe78421894064e1e738636a395993c78b813e6e113f03e74e6e4ee73'),
    'inference/adapters/mose3.py': (
        '0e2bad8236c97bb051851df2c99c856ba232630ab8d28d2cfcc16227f7117c8a',
        '0b1ee386872c3d0b904037c7a6020493f3da1c5eed49ba1dcf22803b8e5e8e2d'),
    'inference/adapters/point4d.py': (
        '81c480c1af961a5ed65b25ba78a9d4c7df1460244495ca2706469596b503b59a',
        '102f798a935318c19077d4ad00cdd0354302df442b2a4f2c8491f108d3ba2c94'),
    'inference/adapters/spatrackerv2.py': (
        '75ee1e71b9c87e030123dfa81c82bd43d2ee56410d7fbb6f0de88ba8333550a1',
        '6f184fd2eb38c712bf7bcdca23d43f231cf69fae531961ed2e226ac8135642cf'),
    'inference/adapters/tapip3d.py': (
        '2399fbc9dcdda94de00cb981d60737fc4d65de66abc86c9e4833823720f448a6',
        '1b08cb5d0d244190dba8e64b8809a3e5a2d0e354ea635033a6b241a7b74048ae'),
    'inference/adapters/track4world.py': (
        'c50aede082e501ff89bfbcbefe6916c775e0fd22a0914b6384f712330099ed5d',
        '20fd781940c09e061f3c1fb425277dd0706b71040f5766bb11486456d7622eaf'),
    'evaluation/protocols.py': (
        '50b000facaa31c372e9000da434a27848845d07c565694da863fd1a576d9bd66',
        '90f20e59699cd1ac077e87dc7f20d910042cada5688e3fe53265d5ab2c5561d7'),
    'evaluation/official.py': (
        '22a535df7da42321d04f7032e5f794ac06c156a18aa1b96201dba925b90030f1',
        '62e88e00eb0d38a1ecb61abb9d5a4c801be6d9c65cfffc8982f87870bcd12552'),
    'evaluation/worldtrack.py': (
        '4f8640729b26250eeff5e8dd2bbdcf8f5ebd2e013b6a3e6678d4d6c3f57db40c',
        '838048988de9cbdee94bd42a560d47f9e9b6602242bc41b4224406b983fc4486'),
}


def implementation_digest(path):
    path = Path(path).resolve()
    actual = digest_file(path)
    migrated = _LAYOUT_MOVE.get(path.relative_to(PACKAGE_ROOT).as_posix())
    return migrated[1] if migrated is not None and migrated[0] == actual else actual
