"""Python API tests for MatchRetro's caller-provided SMILES DFS order."""

import unittest

from rdkit import Chem


def canonical_smiles(smiles):
  mol = Chem.MolFromSmiles(smiles)
  if mol is None:
    raise AssertionError(f"invalid test SMILES: {smiles}")
  return Chem.MolToSmiles(mol, isomericSmiles=True)


class TestMolToSmilesGivenOrder(unittest.TestCase):
  def check_valid(self, smiles, order, expected=None):
    mol = Chem.MolFromSmiles(smiles)
    self.assertIsNotNone(mol)
    output = Chem.MolToSmilesGivenOrder(mol, order)
    if expected is not None:
      self.assertEqual(output, expected)
    self.assertEqual(canonical_smiles(output), canonical_smiles(smiles))

  def test_traversal_and_chemistry(self):
    cases = (
        ("CCO", [2, 1, 0], "OCC"),
        ("CC.O", [2, 0, 1], "O.CC"),
        ("C1COCCN1O", [6, 5, 4, 3, 2, 1, 0], "ON1CCOCC1"),
        (
            "[CH3:1][CH2:2][OH:3]",
            [2, 1, 0],
            "[OH:3][CH2:2][CH3:1]",
        ),
        ("", [], ""),
    )
    for smiles, order, expected in cases:
      with self.subTest(smiles=smiles, order=order):
        self.check_valid(smiles, order, expected)

  def test_stereochemistry(self):
    for smiles, order in (
        ("F[C@H](Cl)Br", [0, 1, 2, 3]),
        ("F/C=C/Cl", [3, 2, 1, 0]),
    ):
      with self.subTest(smiles=smiles, order=order):
        self.check_valid(smiles, order)

  def test_tuple_order(self):
    self.check_valid("CCO", (2, 1, 0), "OCC")

  def test_invalid_orders(self):
    mol = Chem.MolFromSmiles("CCO")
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
      with self.subTest(order=order):
        with self.assertRaises(ValueError):
          Chem.MolToSmilesGivenOrder(mol, order)


if __name__ == "__main__":
  unittest.main()
