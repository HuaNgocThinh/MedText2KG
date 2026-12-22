/**
 * Clinical Workbench & Extraction Pipeline Types.
 */

export interface NodeResponse {
  id: string;
  name: string;
  label: string;
  canonical_id: string | null;
  confidence_score: number;
  provenance_offsets: [number, number] | null;
  properties: Record<string, unknown>;
}

export interface EdgeResponse {
  source_id: string;
  target_id: string;
  relation_type: string;
  confidence: number;
  provenance_offsets: [number, number] | null;
}

export interface ConfidenceSummaryResponse {
  mean_confidence: number;
  quarantine_required: boolean;
  total_nodes: number;
  total_edges: number;
}

export interface PipelineProcessRequest {
  text: string;
  document_id?: string;
  enable_deid?: boolean;
  persist_to_graph?: boolean;
}

export interface PipelineProcessResponse {
  document_id: string;
  sanitized_text: string;
  deid_stats: Record<string, unknown>;
  nodes: NodeResponse[];
  edges: EdgeResponse[];
  confidence_summary: ConfidenceSummaryResponse;
  neo4j_status: string;
  duration_ms: number;
  deidentified_text?: string;
  entities?: NodeResponse[];
  relations?: EdgeResponse[];
}

export interface ClinicalSampleCase {
  id: string;
  title: string;
  specialty: string;
  text: string;
  docId?: string;
}

export const SAMPLE_CASES: readonly ClinicalSampleCase[] = [
  {
    id: 'bronchitis',
    title: 'Case 1: Acute Bronchitis',
    specialty: 'Pulmonology',
    docId: 'DOC-BRONCHITIS-001',
    text: 'A 54-year-old male presents with persistent cough, fatigue, and chest discomfort for 4 days. Diagnosed with acute bronchitis. Prescribed amoxicillin 500mg and rest.',
  },
  {
    id: 'phi_test',
    title: 'Case 2: PHI Redaction Test',
    specialty: 'Clinical Compliance',
    docId: 'DOC-PHI-TEST-004',
    text: 'Patient John Doe (DOB: 1982-05-14, SSN: 000-12-3456, Phone: 555-0199) was admitted to St. Jude Hospital on 2026-10-12 complaining of fever and acute fatigue.',
  },
  {
    id: 'synthetic_clean',
    title: 'Case 3: Synthetic Clean Case',
    specialty: 'Endocrinology',
    docId: 'DOC-SYNTHETIC-001',
    text: 'Patient diagnosed with Type 2 Diabetes Mellitus presents with polyuria and polydipsia. Prescribed Metformin 500mg twice daily.',
  },
  {
    id: 'pneumonia',
    title: 'Community-Acquired Pneumonia Case',
    specialty: 'Pulmonology',
    docId: 'DOC-PNEUMONIA-001',
    text: 'A 68-year-old male presents with persistent productive cough, high fever of 39.1C, and pleuritic chest pain. Chest radiograph demonstrates right lower lobe consolidation consistent with acute bacterial pneumonia. Sputum culture revealed Streptococcus pneumoniae. Prescribed intravenous Ceftriaxone 1g daily and oral Azithromycin 500mg daily for atypical coverage.',
  },
  {
    id: 'diabetes_ckd',
    title: 'Type 2 Diabetes with Renal Impairment',
    specialty: 'Endocrinology & Nephrology',
    docId: 'DOC-DIABETES-002',
    text: 'A 54-year-old female with long-standing Type 2 Diabetes Mellitus presents for routine evaluation. Laboratory examination reveals elevated HbA1c of 9.2% and declining renal function with eGFR 28 mL/min/1.73m2 indicating Stage 4 Chronic Kidney Disease. Due to severe renal impairment, Metformin is contraindicated and immediately discontinued to prevent lactic acidosis. Initiated Linagliptin 5mg daily and basal Insulin glargine.',
  },
  {
    id: 'cardio_htn',
    title: 'Acute Coronary Syndrome & Hypertension',
    specialty: 'Cardiology',
    docId: 'DOC-ACS-003',
    text: 'A 62-year-old male smoker presented to the Emergency Department with substernal crushing chest pain radiating to the left arm and jaw. Electrocardiogram revealed ST-segment elevation in leads V1-V4. Serum troponin I was significantly elevated at 4.2 ng/mL. Diagnosis of Acute Myocardial Infarction confirmed. Patient received Aspirin 325mg, Clopidogrel 600mg loading dose, and Atorvastatin 80mg. Emergent percutaneous coronary intervention was successfully performed.',
  },
] as const;

