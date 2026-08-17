//
//  Copyright (C) 2026 MatchRetro contributors
//
//   @@ All Rights Reserved @@
//  This file is part of the RDKit.
//  The contents are covered by the terms of the BSD license
//  which is included in the file license.txt, found at the root
//  of the RDKit source tree.
//

#include <catch2/catch_all.hpp>

#include <GraphMol/RDKitBase.h>
#include <GraphMol/SmilesParse/SmilesParse.h>
#include <GraphMol/SmilesParse/SmilesWrite.h>
#include <RDGeneral/Exceptions.h>

using namespace RDKit;

namespace {
std::unique_ptr<ROMol> molFromSmiles(const std::string &smiles) {
  auto mol = std::unique_ptr<ROMol>(SmilesToMol(smiles));
  REQUIRE(mol);
  return mol;
}

void checkTraversalAndChemistry(const std::string &input,
                                const UINT_VECT &requestedOrder,
                                const char *expectedOutput = nullptr) {
  auto mol = molFromSmiles(input);
  const auto canonicalInput = MolToSmiles(*mol);
  const auto output = MolToSmilesGivenOrder(*mol, requestedOrder);

  if (expectedOutput) {
    CHECK(output == expectedOutput);
  }

  if (requestedOrder.empty()) {
    CHECK(mol->getNumAtoms() == 0);
  } else {
    UINT_VECT actualOrder;
    REQUIRE(mol->hasProp(common_properties::_smilesAtomOutputOrder));
    mol->getProp(common_properties::_smilesAtomOutputOrder, actualOrder);
    CHECK(actualOrder == requestedOrder);
  }

  auto outputMol = molFromSmiles(output);
  CHECK(MolToSmiles(*outputMol) == canonicalInput);
}
}  // namespace

TEST_CASE("SMILES generation from a caller-provided DFS order",
          "[SMILES][MatchRetro]") {
  SECTION("linear molecule") {
    checkTraversalAndChemistry("CCO", {2, 1, 0}, "OCC");
  }

  SECTION("disconnected fragments") {
    checkTraversalAndChemistry("CC.O", {2, 0, 1}, "O.CC");
  }

  SECTION("heterocycle") {
    checkTraversalAndChemistry("C1COCCN1O", {6, 5, 4, 3, 2, 1, 0},
                               "ON1CCOCC1");
  }

  SECTION("atom mapping is preserved") {
    checkTraversalAndChemistry("[CH3:1][CH2:2][OH:3]", {2, 1, 0},
                               "[OH:3][CH2:2][CH3:1]");
  }

  SECTION("stereochemistry is preserved") {
    checkTraversalAndChemistry("F[C@H](Cl)Br", {0, 1, 2, 3});
  }

  SECTION("double-bond stereochemistry is preserved") {
    checkTraversalAndChemistry("F/C=C/Cl", {3, 2, 1, 0});
  }

  SECTION("empty molecule") {
    checkTraversalAndChemistry("", {}, "");
  }
}

TEST_CASE("invalid caller-provided DFS orders raise value errors",
          "[SMILES][MatchRetro]") {
  auto mol = molFromSmiles("CCO");

  CHECK_THROWS_AS(MolToSmilesGivenOrder(*mol, {0, 1}), ValueErrorException);
  CHECK_THROWS_AS(MolToSmilesGivenOrder(*mol, {0, 0, 2}),
                  ValueErrorException);
  CHECK_THROWS_AS(MolToSmilesGivenOrder(*mol, {0, 1, 3}),
                  ValueErrorException);
  CHECK_THROWS_AS(MolToSmilesGivenOrder(*mol, {0, 2, 1}),
                  ValueErrorException);
}
