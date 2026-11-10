/**
 * Enterprise Authentication & RBAC Types (R5-01 / R5-02).
 */

export type UserRole =
  | 'CLINICIAN'
  | 'REVIEWER'
  | 'AUDITOR'
  | 'SYSTEM_ADMIN'
  | 'CLINICAL_RESEARCHER'
  | 'PHYSICIAN_REVIEWER';

export interface AuthenticatedUser {
  user_id: string;
  username: string;
  email: string;
  roles: UserRole[];
  role?: UserRole;
  tenant_id: string;
  is_active?: boolean;
}

export interface TenantOption {
  id: string;
  name: string;
  description: string;
}

export interface AuthPreset {
  id: string;
  label: string;
  token: string;
  role: UserRole;
  description: string;
  user: AuthenticatedUser;
}

export const PRESET_TENANTS: readonly TenantOption[] = [
  {
    id: 'tenant_hospital_a',
    name: 'Hospital Alpha (Memorial)',
    description: 'Oncology & Cardiology Specialized Center',
  },
  {
    id: 'tenant_hospital_b',
    name: 'Hospital Beta (Metropolitan)',
    description: 'General & Emergency Medicine Healthcare System',
  },
  {
    id: 'default_tenant',
    name: 'System Default / Universal',
    description: 'Universal Clinical Research Tenant',
  },
] as const;

export const PRESET_USERS: readonly AuthPreset[] = [
  {
    id: 'clinician',
    label: 'Clinician / Attending Physician',
    token: 'demo-clinician',
    role: 'CLINICIAN',
    description: 'Direct clinical narrative extraction and graph exploration',
    user: {
      user_id: 'usr-demo-clinician',
      username: 'demo_clinician',
      email: 'clinician@hospital.org',
      roles: ['CLINICIAN'],
      tenant_id: 'tenant_hospital_a',
      is_active: true,
    },
  },
  {
    id: 'reviewer',
    label: 'Physician Reviewer (HITL)',
    token: 'demo-reviewer',
    role: 'REVIEWER',
    description: 'Quarantine review and low-confidence entity adjudication',
    user: {
      user_id: 'usr-demo-reviewer',
      username: 'demo_reviewer',
      email: 'reviewer@hospital.org',
      roles: ['REVIEWER'],
      tenant_id: 'tenant_hospital_a',
      is_active: true,
    },
  },
  {
    id: 'auditor',
    label: 'Compliance Officer / Auditor',
    token: 'demo-auditor',
    role: 'AUDITOR',
    description: 'PHI audit trail inspection and compliance reporting',
    user: {
      user_id: 'usr-demo-auditor',
      username: 'demo_auditor',
      email: 'auditor@hospital.org',
      roles: ['AUDITOR'],
      tenant_id: 'default_tenant',
      is_active: true,
    },
  },
  {
    id: 'admin',
    label: 'Enterprise System Administrator',
    token: 'demo-admin',
    role: 'SYSTEM_ADMIN',
    description: 'Full unconstrained multi-tenant access and configuration',
    user: {
      user_id: 'usr-demo-admin',
      username: 'demo_admin',
      email: 'admin@hospital.org',
      roles: ['SYSTEM_ADMIN'],
      tenant_id: 'default_tenant',
      is_active: true,
    },
  },
] as const;

