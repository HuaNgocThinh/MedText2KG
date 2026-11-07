// @ts-check

const TEST_NARRATIVES = {
  bronchitis: {
    docId: 'DOC-BRONCHITIS-001',
    text: 'A 54-year-old male presents with persistent cough, fatigue, and chest discomfort for 4 days. Diagnosed with acute bronchitis. Prescribed amoxicillin 500mg and rest.',
  },
  phi_test: {
    docId: 'DOC-PHI-TEST-004',
    text: 'Patient John Doe (DOB: 1982-05-14, SSN: 000-12-3456, Phone: 555-0199) was admitted to St. Jude Hospital on 2026-10-12 complaining of fever and acute fatigue.',
  },
  synthetic_clean: {
    docId: 'DOC-SYNTHETIC-001',
    text: 'Patient diagnosed with Type 2 Diabetes Mellitus presents with polyuria and polydipsia. Prescribed Metformin 500mg twice daily.',
  },
};

const BATCH_TEST_PAYLOAD = [
  'Patient diagnosed with Acute Bronchitis and persistent cough.',
  'Patient exhibits high fever, headache and acute fatigue.',
];

module.exports = {
  TEST_NARRATIVES,
  BATCH_TEST_PAYLOAD,
};
