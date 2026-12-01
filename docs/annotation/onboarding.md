# Onboarding checklist for readers and adjudicators

## Who we are looking for

- **Reader:** an echo-trained cardiologist or cardiology fellow. A credentialed cardiac
  sonographer is fine for the visual estimate (Mode V). An internal medicine resident with
  echo exposure is acceptable only for the report check (Mode R).
- **Adjudicator:** an attending cardiologist with echo board certification (NBE, EACVI or
  equivalent). The adjudicator must not be the reader.

## Checklist

1. **Training and credentialing.** Complete the CITI "Data or Specimens Only Research"
   course, then apply for PhysioNet credentialing. Allow 1–3 weeks for approval, so start
   this today.
2. **Data use agreements.** On PhysioNet, sign the agreements for MIMIC-IV, MIMIC-IV-Echo
   and MIMIC-IV-ECG. Send the project lead proof of access (a screenshot of the three
   project pages showing you have access is enough).
3. **Access to the clips.** Either download the listed studies yourself from PhysioNet, or
   use project-approved storage. No personal cloud drives.
4. **Viewer.** Install a DICOM viewer (Horos, Weasis or RadiAnt) and open one practice
   study to check that cine loops play.
5. **Guide and practice.** Read [annotator_guide.md](annotator_guide.md), about 10 minutes,
   then do 3 practice cases. Practice cases are not counted. The project lead generates
   them from outside the sample with `select_annotation_cases.py --practice 3`, which
   writes a separate `practice_sheet.xlsx`.
6. **Do the read.** Fill in the sheet and return it through approved storage only.

## Role-specific notes

- The reader never sees an adjudication sheet, the recorded labels (in Mode V) or any model
  output.
- The adjudicator receives only the flagged cases, with the reader's answer and the recorded
  label side by side, and reviews the study independently before deciding.
- If you are asked to do both roles, say so. One person cannot adjudicate their own reads.

## Questions

Contact `<project contact>`.
