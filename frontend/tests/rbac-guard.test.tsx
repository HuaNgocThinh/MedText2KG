import React from 'react';
import { describe, it, expect, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import { RoleGuard } from '@/components/layout/RoleGuard';
import { useAuthStore } from '@/stores/auth-store';

describe('RoleGuard Component', () => {
  beforeEach(() => {
    useAuthStore.setState({
      token: 'demo-token',
      user: null,
      isAuthenticated: true,
      isLoading: false,
    });
  });

  it('blocks CLINICIAN from viewing REVIEWER-only content and renders 403 card', () => {
    useAuthStore.setState({
      user: {
        user_id: 'usr-clinician-01',
        username: 'Dr. Clinician',
        email: 'clinician@hospital.org',
        roles: ['CLINICIAN'],
        tenant_id: 'tenant_hospital_a',
      },
    });

    render(
      <RoleGuard requiredRoles={['REVIEWER', 'SYSTEM_ADMIN']}>
        <div>Quarantine Review Queue</div>
      </RoleGuard>
    );

    expect(screen.queryByText('Quarantine Review Queue')).not.toBeInTheDocument();
    expect(screen.getByText(/403 Forbidden/i)).toBeInTheDocument();
    expect(screen.getByText(/REVIEWER or SYSTEM_ADMIN/i)).toBeInTheDocument();
  });

  it('allows REVIEWER to access quarantine review queue', () => {
    useAuthStore.setState({
      user: {
        user_id: 'usr-reviewer-01',
        username: 'Dr. Reviewer',
        email: 'reviewer@hospital.org',
        roles: ['REVIEWER'],
        tenant_id: 'tenant_hospital_a',
      },
    });

    render(
      <RoleGuard requiredRoles={['REVIEWER', 'SYSTEM_ADMIN']}>
        <div>Quarantine Review Queue</div>
      </RoleGuard>
    );

    expect(screen.getByText('Quarantine Review Queue')).toBeInTheDocument();
  });

  it('allows backward-compatible PHYSICIAN_REVIEWER to access REVIEWER content', () => {
    useAuthStore.setState({
      user: {
        user_id: 'usr-physician-01',
        username: 'Dr. Physician',
        email: 'physician@hospital.org',
        roles: ['PHYSICIAN_REVIEWER'],
        tenant_id: 'tenant_hospital_a',
      },
    });

    render(
      <RoleGuard requiredRoles={['REVIEWER']}>
        <div>Adjudication Dashboard</div>
      </RoleGuard>
    );

    expect(screen.getByText('Adjudication Dashboard')).toBeInTheDocument();
  });

  it('allows SYSTEM_ADMIN superuser access across all role-guarded routes', () => {
    useAuthStore.setState({
      user: {
        user_id: 'usr-admin-01',
        username: 'Admin Root',
        email: 'admin@hospital.org',
        roles: ['SYSTEM_ADMIN'],
        tenant_id: 'default_tenant',
      },
    });

    render(
      <div>
        <RoleGuard requiredRoles={['REVIEWER']}>
          <div>Quarantine Adjudication</div>
        </RoleGuard>
        <RoleGuard requiredRoles={['AUDITOR']}>
          <div>Audit Trail Logs</div>
        </RoleGuard>
      </div>
    );

    expect(screen.getByText('Quarantine Adjudication')).toBeInTheDocument();
    expect(screen.getByText('Audit Trail Logs')).toBeInTheDocument();
  });

  it('renders custom fallback when provided and unauthorized', () => {
    useAuthStore.setState({
      user: {
        user_id: 'usr-clinician-02',
        username: 'Dr. Clinician 2',
        email: 'clinician2@hospital.org',
        roles: ['CLINICIAN'],
        tenant_id: 'tenant_hospital_a',
      },
    });

    render(
      <RoleGuard
        requiredRoles={['AUDITOR']}
        fallback={<div>Custom Fallback: Auditor Only Area</div>}
      >
        <div>Auditor Logs</div>
      </RoleGuard>
    );

    expect(screen.queryByText('Auditor Logs')).not.toBeInTheDocument();
    expect(screen.getByText('Custom Fallback: Auditor Only Area')).toBeInTheDocument();
  });
});

