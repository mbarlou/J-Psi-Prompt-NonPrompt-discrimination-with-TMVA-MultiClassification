#include <cstdlib>
#include <iostream>
#include <string>
#include <algorithm>
#include <cmath>

#include "TFile.h"
#include "TTree.h"
#include "TCut.h"
#include "TString.h"
#include "TMVA/Tools.h"
#include "TMVA/Factory.h"
#include "TMVA/DataLoader.h"
#include "TMVA/TMVAGui.h"

// Training / testing macro for Prompt vs NonPrompt vs Background (multiclass BDTG)

void PNPB_BDTG_TrainingTesting(double pTmin = 0.01, double pTmax = 1.5)
{
  // ----------------------------
  // Input files / trees
  // ----------------------------
  TFile *fin_s = TFile::Open("tree_MC_merged_reducedAO2D_LHC25c3b_February19th.root", "READ");
  TFile *fin_b = TFile::Open("tree_data_merged.root", "READ");

  if (!fin_s || fin_s->IsZombie()) {
    std::cerr << "ERROR: cannot open MC file.\n";
    return;
  }
  if (!fin_b || fin_b->IsZombie()) {
    std::cerr << "ERROR: cannot open data file.\n";
    return;
  }

  TTree *treeSig_prompt    = (TTree *)fin_s->Get("DF_2365199986389472/O2rtdimuonall");
  TTree *treeSig_nonprompt = (TTree *)fin_s->Get("DF_2365199986389472/O2rtdimuonall");
  TTree *treeBkg           = (TTree *)fin_b->Get("O2rtdimuonall");

  if (!treeSig_prompt || !treeSig_nonprompt || !treeBkg) {
    std::cerr << "ERROR: could not get one or more TTrees. Check tree paths.\n";
    return;
  }

  // ----------------------------
  // Output file
  // ----------------------------
  TString outFileName = Form("Training_JPsi_BDTG_pT%.2fto%.2f.root", pTmin, pTmax);
  TFile *fout = TFile::Open(outFileName, "RECREATE");

  // ----------------------------
  // TMVA setup
  // ----------------------------
  TMVA::Tools::Instance();
  TMVA::Factory *factory =
      new TMVA::Factory("TMVAMulticlass", fout,
                        "V:!Silent:Color:DrawProgressBar:Transformations=I:AnalysisType=multiclass");
  TMVA::DataLoader *dataloader = new TMVA::DataLoader("dataset");

  // ----------------------------
  // Input variables
  // ----------------------------
  dataloader->AddVariable("fTauz", 'F');
  dataloader->AddVariable("fFwdDcaX1", 'F');
  dataloader->AddVariable("fFwdDcaT2 := sqrt(fFwdDcaX2*fFwdDcaX2 + fFwdDcaY2*fFwdDcaY2)", 'F');
  dataloader->AddVariable("fChi2MatchMCHMFT1", 'F');
  dataloader->AddVariable("fChi2MatchMCHMFT2", 'F');
  dataloader->AddVariable("fChi2MatchMCHMID1", 'F');
  dataloader->AddVariable("fChi2MatchMCHMID2", 'F');

  // ----------------------------
  // Spectators (not used for training)
  // ----------------------------
  dataloader->AddSpectator("fMass", 'F');
  dataloader->AddSpectator("fPt", 'F');
  dataloader->AddSpectator("fEta", 'F');
  dataloader->AddSpectator("fPhi", 'F');

  // ----------------------------
  // Cuts
  // ----------------------------
  TCut isSideBands = "(fMass > 2.5 && fMass < 2.8) || (fMass>3.25 && fMass<3.55) || (fMass > 3.8 && fMass < 4.5)";
  TCut isPeak      = "fMass > 2.9 && fMass < 3.25";
  TCut ptcut       = Form("fPt > %f && fPt < %f", pTmin, pTmax);
  TCut cutonTauz   = "fTauz > -0.02 && fTauz < 0.02"; // to focus on the region where prompt/non-prompt separation is relevant; adjust as needed
  TCut cutonChi2   = "fChi2MatchMCHMFT1 < 200 && fChi2MatchMCHMFT2 < 200"; // example cut to remove very bad matches; adjust as needed, maybe 100 or 200 is sufficient
  TCut cutonDca    = "fFwdDcaX1 > -1.0 && fFwdDcaX1 < 1.0"; 
  TCut commonCuts  = ptcut && cutonTauz && cutonChi2 && cutonDca; // common cuts for all categories

  TCut isPrompt    = "fMcDecision == 1";
  TCut isNonPrompt = "fMcDecision == 2";

  // Background is taken from DATA sidebands; do not require fMcDecision there unless the branch exists.
  TCut isBackground = "1";
  if (treeBkg->GetBranch("fMcDecision") != nullptr) {
    isBackground = "fMcDecision == 0";
  }

  TCut cutPrompt    = commonCuts && isPeak      && isPrompt;
  TCut cutNonPrompt = commonCuts && isPeak      && isNonPrompt;
  TCut cutBkg       = commonCuts && isSideBands && isBackground;

  // ----------------------------
  // Add trees (multiclass)
  // ----------------------------
  dataloader->AddTree(treeSig_prompt, "Prompt", 2.0, cutPrompt);
  dataloader->AddTree(treeSig_nonprompt, "NonPrompt", 3.0, cutNonPrompt);
  dataloader->AddTree(treeBkg, "Background", 1.0, cutBkg);

  // ----------------------------
  // Entry counts and split
  // ----------------------------
  Long64_t nP  = treeSig_prompt->GetEntries(cutPrompt);
  Long64_t nNP = treeSig_nonprompt->GetEntries(cutNonPrompt);
  Long64_t nB  = treeBkg->GetEntries(cutBkg);

  std::cout << "Prompt after cuts:    " << nP  << "\n";
  std::cout << "NonPrompt after cuts: " << nNP << "\n";
  std::cout << "Bkg after cuts:       " << nB  << "\n";

  // In case you want to train and test with equal Nof Events for each class
  /*Long64_t nMin = std::min({nP, nNP, nB});
  if (nMin < 10) {
    std::cerr << "ERROR: too few events after cuts (min=" << nMin << "). Check your cuts / input trees.\n";
    return;
  }
  Long64_t nUse   = nMin;
  Long64_t nTrain = nUse / 2;
  Long64_t nTest  = nUse - nTrain;*/

  TString splitOpt = Form("nTrain_Prompt=%lld:nTest_Prompt=%lld:"
                          "nTrain_NonPrompt=%lld:nTest_NonPrompt=%lld:"
                          "nTrain_Background=%lld:nTest_Background=%lld:"
                          "SplitMode=Random:NormMode=NumEvents:V",
                          // (long long)nTrain, (long long)nTest,
                          // (long long)nTrain, (long long)nTest,
                          // (long long)nTrain, (long long)nTest,
                          (long long)nP/2, (long long)nP/2,
                          (long long)nNP/2, (long long)nNP/2,
                          (long long)nB/2, (long long)nB/2);

  dataloader->PrepareTrainingAndTestTree("", splitOpt);

  // ----------------------------
  // Book method (BDTG multiclass)
  // ----------------------------
  factory->BookMethod(dataloader, TMVA::Types::kBDT, "BDTG",
                      "!H:!V:"
                      "BoostType=Grad:"
                      "NTrees=1800:"
                      "MaxDepth=3:"
                      "Shrinkage=0.1:" 
                      "UseBaggedBoost:"
                      "BaggedSampleFraction=0.5:"
                      "nCuts=200:"
                      "MinNodeSize=10.%"); 

  // ----------------------------
  // Train / test / evaluate
  // ----------------------------
  factory->TrainAllMethods();
  factory->TestAllMethods();
  factory->EvaluateAllMethods();

  fout->Close();

  std::cout << "==> Wrote root file: " << outFileName << std::endl;

  delete factory;
  delete dataloader;
  fin_s->Close();
  fin_b->Close();
}
