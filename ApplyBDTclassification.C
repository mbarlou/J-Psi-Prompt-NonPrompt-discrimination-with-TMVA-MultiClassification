#include <cmath>
#include <iostream>
#include <vector>
#include <algorithm>

#include "TFile.h"
#include "TTree.h"
#include "TH1D.h"
#include "TCanvas.h"
#include "TString.h"

#include "TMVA/Reader.h"

static TString CutTag(double c)
{
  TString s = Form("%+.3f", c);
  s.ReplaceAll("+", "p");
  s.ReplaceAll("-", "m");
  s.ReplaceAll(".", "p");
  return s;
}

// Apply a TMVA multiclass BDTG (Prompt / NonPrompt / Background) to a tree
// and write invariant-mass histograms for different score cuts.

// IMPORTANT:
//  - The variables + order must match the training exactly.
//  - Class indices assume the training AddTree order:
//      0 = Prompt, 1 = NonPrompt, 2 = Background

void ApplyBDTmulticlass(double pTmin = 0.0,
                        double pTmax = 4.0,
                        const char* inFile   = "tree_data_merged.root",
                        const char* treeName = "O2rtdimuonall",
                        const char* weightXml = "dataset/weights/TMVAMulticlass_BDTG.weights.xml",
                        const char* outFile  = "fMass_BDTG_NCuts200.root")
{
  // --- Input
  TFile* fIn = TFile::Open(inFile, "READ");
  if (!fIn || fIn->IsZombie()) {
    std::cerr << "ERROR: cannot open input file: " << inFile << "\n";
    return;
  }

  TTree* tree = dynamic_cast<TTree*>(fIn->Get(treeName));
  if (!tree) {
    std::cerr << "ERROR: cannot find tree '" << treeName << "' in file " << inFile << "\n";
    return;
  }

  // --- Output
  TFile* fOut = TFile::Open(outFile, "RECREATE");
  if (!fOut || fOut->IsZombie()) {
    std::cerr << "ERROR: cannot create output file: " << outFile << "\n";
    return;
  }

  // --- TMVA reader
  TMVA::Reader *reader = new TMVA::Reader( "!Color:!Silent" );

  float var[7] = {0.f};
  float spe[4]  = {0.f};

  // Variables (must match training)
  float fFwdDcaX2, fFwdDcaY2, fFwdDcaT2;

  reader->AddVariable("fTauz", &var[0]);
  reader->AddVariable("fFwdDcaX1", &var[1]); 
  reader->AddVariable("fFwdDcaT2 := sqrt(fFwdDcaX2*fFwdDcaX2 + fFwdDcaY2*fFwdDcaY2)", &var[2]);
  reader->AddVariable("fChi2MatchMCHMFT1", &var[3]); 
  reader->AddVariable("fChi2MatchMCHMFT2", &var[4]); 
  reader->AddVariable("fChi2MatchMCHMID1", &var[5]); 
  reader->AddVariable("fChi2MatchMCHMID2", &var[6]); 

  reader->AddSpectator("fMass", &spe[0]);
  reader->AddSpectator("fPt", &spe[1]); 
  reader->AddSpectator("fEta", &spe[2]); 
  reader->AddSpectator("fPhi", &spe[3]);
   
  reader->BookMVA("BDTG", "dataset/weights/TMVAMulticlass_BDTG.weights.xml");
  tree->SetBranchAddress("fTauz", &var[0]);
  tree->SetBranchAddress("fFwdDcaX1", &var[1]); 
  tree->SetBranchAddress("fChi2MatchMCHMFT1", &var[3]); 
  tree->SetBranchAddress("fChi2MatchMCHMFT2", &var[4]); 
  tree->SetBranchAddress("fChi2MatchMCHMID1", &var[5]); 
  tree->SetBranchAddress("fChi2MatchMCHMID2", &var[6]); 

  tree->SetBranchAddress("fMass", &spe[0]);
  tree->SetBranchAddress("fPt", &spe[1]);
  tree->SetBranchAddress("fEta", &spe[2]);
  tree->SetBranchAddress("fPhi", &spe[3]);

  tree->SetBranchAddress("fFwdDcaX2", &fFwdDcaX2);
  tree->SetBranchAddress("fFwdDcaY2", &fFwdDcaY2);

  for (Long64_t i = 0; i < tree->GetEntries(); ++i) {
  tree->GetEntry(i);
  fFwdDcaT2 = std::sqrt(fFwdDcaX2*fFwdDcaX2 + fFwdDcaY2*fFwdDcaY2);
  }
  // --- Histograms
  TH1D* hMassAll = new TH1D("fMass_original",
                           "fMass (no BDTG cut);m_{#mu#bar{#mu}} (GeV/c^{2});Entries",
                           300, 2.0, 5.0);
  hMassAll->Sumw2();

  // Typical multiclass scores are in [0,1]
  std::vector<double> cuts = {0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70};

  std::vector<TH1D*> hPrompt(cuts.size(), nullptr);
  std::vector<TH1D*> hNonPrompt(cuts.size(), nullptr);
  std::vector<TH1D*> hBkg(cuts.size(), nullptr);

  for (size_t ic = 0; ic < cuts.size(); ++ic) {
    const double c = cuts[ic];

    hPrompt[ic] = new TH1D("fMass_BDTG_Prompt_" + CutTag(c),
                          Form("fMass Prompt-like (score>%.3f);m_{#mu#bar{#mu}} (GeV/c^{2});Entries", c),
                          300, 2.0, 5.0);
    hPrompt[ic]->Sumw2();

    hNonPrompt[ic] = new TH1D("fMass_BDTG_NonPrompt_" + CutTag(c),
                             Form("fMass NonPrompt-like (score>%.3f);m_{#mu#bar{#mu}} (GeV/c^{2});Entries", c),
                             300, 2.0, 5.0);
    hNonPrompt[ic]->Sumw2();

    hBkg[ic] = new TH1D("fMass_BDTG_Bkg_" + CutTag(c),
                       Form("fMass Background-like (score>%.3f);m_{#mu#bar{#mu}} (GeV/c^{2});Entries", c),
                       300, 2.0, 5.0);
    hBkg[ic]->Sumw2();
  }

  // --- Event loop
  const Long64_t nEnt = tree->GetEntries();
  for (Long64_t i = 0; i < nEnt; ++i) {
    tree->GetEntry(i);

    // Apply same kinematic/candidate preselection as training (at least the essentials)
    if (spe[1] < pTmin || spe[1] >= pTmax) continue;
    if (var[0] <= -25.f) continue;

    hMassAll->Fill(spe[0]);

    // Evaluate 3-class scores
    const auto scores = reader->EvaluateMulticlass("BDTG");
    if (scores.size() < 3) continue;

    const double sPrompt    = scores[0];
    const double sNonPrompt = scores[1];
    const double sBkg       = scores[2];

    for (size_t ic = 0; ic < cuts.size(); ++ic) {
      const double c = cuts[ic];

      const bool isPromptLike = (sPrompt > c) && (sPrompt > sNonPrompt) && (sPrompt > sBkg);
      const bool isNonPromptLike = (sNonPrompt > c) && (sNonPrompt > sPrompt) && (sNonPrompt > sBkg);
      const bool isBkgLike = (sBkg > c) && (sBkg > sPrompt) && (sBkg > sNonPrompt);

      if (isPromptLike)    hPrompt[ic]->Fill(spe[0]);
      if (isNonPromptLike) hNonPrompt[ic]->Fill(spe[0]);
      if (isBkgLike)       hBkg[ic]->Fill(spe[0]);
    }
  }

  // --- Write
  fOut->cd();
  hMassAll->Write();

  for (auto* h : hPrompt)    h->Write();
  for (auto* h : hNonPrompt) h->Write();
  for (auto* h : hBkg)       h->Write();

  // Optional: quick canvases
  TCanvas* cP  = new TCanvas("cPrompt", "Prompt-like", 900, 700);
  cP->SetLogy();
  hMassAll->Draw("E");
  for (auto* h : hPrompt) h->Draw("Esame");
  cP->Write();

  TCanvas* cNP = new TCanvas("cNonPrompt", "NonPrompt-like", 900, 700);
  cNP->SetLogy();
  hMassAll->Draw("E");
  for (auto* h : hNonPrompt) h->Draw("Esame");
  cNP->Write();

  TCanvas* cB  = new TCanvas("cBkg", "Background-like", 900, 700);
  cB->SetLogy();
  hMassAll->Draw("E");
  for (auto* h : hBkg) h->Draw("Esame");
  cB->Write();

  fOut->Close();
  fIn->Close();

  std::cout << "Wrote: " << outFile << "\n";
}
