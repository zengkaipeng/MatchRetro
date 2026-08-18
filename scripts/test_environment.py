#!/usr/bin/env python3
import argparse
import importlib
import os
import sys
from pathlib import Path


def canonical_smiles(chem, smiles):
    mol = chem.MolFromSmiles(smiles)
    assert mol is not None, smiles
    return chem.MolToSmiles(mol, isomericSmiles=True)


def test_rdkit(expect_prefix=None, rdkit_profile="modified"):
    import rdkit
    from rdkit import Chem, rdBase

    module_path = Path(Chem.__file__).resolve()
    print(f"RDKit upstream version: {rdBase.rdkitVersion}")
    print(f"RDKit package version: {rdkit.__version__}")
    print(f"RDKit Chem module: {module_path}")
    assert rdBase.rdkitVersion == "2024.09.2", rdBase.rdkitVersion
    assert rdkit.__version__ == "2024.09.2"

    if expect_prefix:
        prefix = Path(expect_prefix).resolve()
        assert module_path.is_relative_to(prefix), (module_path, prefix)

    if rdkit_profile == "official":
        assert not hasattr(rdkit, "__matchretro_version__")
        assert not hasattr(Chem, "MolToSmilesGivenOrder")
        mol = Chem.MolFromSmiles("C1COCCN1O")
        assert Chem.MolToSmiles(mol) == "ON1CCOCC1"
        print("Official RDKit inference smoke test: PASS")
        return

    print(f"MatchRetro RDKit version: {rdkit.__matchretro_version__}")
    assert rdkit.__upstream_version__ == rdBase.rdkitVersion
    assert rdkit.__matchretro_patch__ == "1"
    assert rdkit.__matchretro_version__ == "2024.09.2+matchretro.1"
    assert hasattr(Chem, "MolToSmilesGivenOrder")

    cases = [
        ("CCO", [2, 1, 0], "OCC"),
        ("CC.O", [2, 0, 1], "O.CC"),
        ("C1COCCN1O", [6, 5, 4, 3, 2, 1, 0], "ON1CCOCC1"),
        (
            "[CH3:1][CH2:2][OH:3]",
            [2, 1, 0],
            "[OH:3][CH2:2][CH3:1]",
        ),
        ("", [], ""),
    ]
    for smiles, order, expected in cases:
        mol = Chem.MolFromSmiles(smiles)
        actual = Chem.MolToSmilesGivenOrder(mol, order)
        assert actual == expected, (smiles, order, actual, expected)
        assert canonical_smiles(Chem, actual) == canonical_smiles(Chem, smiles)

    tuple_actual = Chem.MolToSmilesGivenOrder(Chem.MolFromSmiles("CCO"), (2, 1, 0))
    assert tuple_actual == "OCC"

    stereo_cases = (
        ("F[C@H](Cl)Br", [0, 1, 2, 3]),
        ("F/C=C/Cl", [3, 2, 1, 0]),
    )
    for stereo, order in stereo_cases:
        stereo_mol = Chem.MolFromSmiles(stereo)
        stereo_out = Chem.MolToSmilesGivenOrder(stereo_mol, order)
        assert canonical_smiles(Chem, stereo_out) == canonical_smiles(Chem, stereo)

    invalid_orders = (
        [0, 1],
        [0, 0, 2],
        [0, 1, 3],
        [-1, 0, 1],
        [0, 2, 1],
        None,
        "",
        [0, 1, 1.5],
    )
    for order in invalid_orders:
        try:
            Chem.MolToSmilesGivenOrder(Chem.MolFromSmiles("CCO"), order)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid dfsOrder did not raise ValueError: {order}")

    print("Modified RDKit ordered-SMILES tests: PASS")


def test_project_environment(
    repo_root, require_cuda, include_rdkit_dependent_imports=True
):
    versions = {}
    for module_name in ("numpy", "pandas", "numba", "torch", "torch_geometric", "ogb"):
        module = importlib.import_module(module_name)
        versions[module_name] = getattr(module, "__version__", "unknown")
    print("Project dependencies:")
    for name, version in versions.items():
        print(f"  {name}: {version}")

    # This is a runtime contract, not only a Conda solver preference. Checking
    # the imported module also catches a pip package shadowing Conda metadata.
    assert versions["numpy"] == "1.24.3", versions["numpy"]

    import torch

    print(f"PyTorch CUDA build: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if require_cuda:
        assert torch.cuda.is_available()
        tensor = torch.arange(4, device="cuda")
        assert tensor.sum().item() == 6
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")

    extension_modules = (
        "pyg_lib",
        "torch_scatter",
        "torch_sparse",
        "torch_cluster",
        "torch_spline_conv",
    )
    print("PyG optional acceleration modules:")
    for name in extension_modules:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "installed")
            print(f"  {name}: {version}")
        except ImportError:
            print(f"  {name}: not installed")

    if repo_root:
        repo_root = repo_root.resolve()
        os.chdir(repo_root)
        sys.path.insert(0, str(repo_root))
        importlib.import_module("model.matchretro")
        importlib.import_module("model.ualign")
        if include_rdkit_dependent_imports:
            importlib.import_module("utils.Dataset")
        gat_module = importlib.import_module(
            "model.encoder.gnn_layers.ChiralAwareGATConv"
        )
        layer = gat_module.ChiralAwareGATConv(
            in_channels=4, out_channels=2, heads=2, edge_dim=3
        ).eval()
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        edge_attr = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 10
        with torch.no_grad():
            output = layer(x, edge_index, edge_attr)
        assert output.shape == (3, 4), output.shape
        assert torch.isfinite(output).all()
        scope = "full" if include_rdkit_dependent_imports else "pre-RDKit"
        print(f"MatchRetro {scope} import and ChiralAwareGATConv smoke test: PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rdkit-only", action="store_true")
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--expect-prefix", type=Path)
    parser.add_argument(
        "--rdkit-profile",
        choices=("official", "modified"),
        default="modified",
    )
    args = parser.parse_args()

    if args.rdkit_only and args.python_only:
        parser.error("--rdkit-only and --python-only are mutually exclusive")
    if not args.python_only:
        test_rdkit(args.expect_prefix, args.rdkit_profile)
    if not args.rdkit_only:
        test_project_environment(
            args.repo_root,
            args.require_cuda,
            include_rdkit_dependent_imports=not args.python_only,
        )


if __name__ == "__main__":
    main()
