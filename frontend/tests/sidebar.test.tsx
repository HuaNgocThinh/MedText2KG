import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import { Sidebar } from '@/components/layout/Sidebar';
import { useAuthStore } from '@/stores/auth-store';

vi.mock('next/navigation', () => ({
  usePathname: () => '/workbench',
}));

describe('Sidebar Component Lock Icon Logic', () => {
  beforeEach(() => {
    useAuthStore.setState({
      token: 'demo-token',
      user: null,
      tenantId: 'tenant_hospital_a',
      isAuthenticated: true,
      isLoading: false,
    });
  });

  it('renders lock icon for Quarantine Review and Audit Trail when user is CLINICIAN', () => {
    useAuthStore.setState({
      user: {
        user_id: 'usr-clinician-01',
        username: 'Dr. Clinician',
        email: 'clinician@hospital.org',
        roles: ['CLINICIAN'],
        tenant_id: 'tenant_hospital_a',
      },
    });

    render(<Sidebar />);

    // Workbench, Explorer, Clinical GraphRAG, Batch are unlocked links
    expect(screen.getByRole('link', { name: /Workbench/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Graph Explorer/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Clinical GraphRAG/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Batch Ingestion/i })).toBeInTheDocument();

    // Quarantine Review and Audit Trail are locked (not links)
    expect(screen.queryByRole('link', { name: /Quarantine Review/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: /Audit Trail/i })).not.toBeInTheDocument();
    expect(screen.getByText('Quarantine Review')).toBeInTheDocument();
    expect(screen.getByText('Audit Trail')).toBeInTheDocument();
  });

  it('unlocks all menus with zero lock icons when user is SYSTEM_ADMIN', () => {
    useAuthStore.setState({
      user: {
        user_id: 'usr-admin-01',
        username: 'Admin Root',
        email: 'admin@hospital.org',
        roles: ['SYSTEM_ADMIN'],
        tenant_id: 'default_tenant',
      },
    });

    render(<Sidebar />);

    // ALL items including Quarantine Review and Audit Trail MUST be unlocked links
    expect(screen.getByRole('link', { name: /Workbench/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Graph Explorer/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Clinical GraphRAG/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Batch Ingestion/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Quarantine Review/i })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /Audit Trail/i })).toBeInTheDocument();
  });
});

