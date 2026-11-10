import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ProtectedRoute } from '@/components/layout/ProtectedRoute';
import { useAuthStore } from '@/stores/auth-store';

const pushMock = vi.fn();

vi.mock('next/navigation', () => ({
  useRouter: () => ({
    push: pushMock,
  }),
  usePathname: () => '/workbench',
}));

describe('ProtectedRoute Component', () => {
  beforeEach(() => {
    pushMock.mockClear();
    useAuthStore.setState({
      token: null,
      user: null,
      isAuthenticated: false,
      isLoading: false,
    });
  });

  it('redirects unauthenticated user to /login', () => {
    render(
      <ProtectedRoute>
        <div>Protected Content</div>
      </ProtectedRoute>
    );

    expect(screen.queryByText('Protected Content')).not.toBeInTheDocument();
    expect(pushMock).toHaveBeenCalledWith('/login');
  });

  it('renders children when user is authenticated', () => {
    useAuthStore.setState({
      token: 'demo-clinician',
      user: {
        user_id: 'usr-01',
        username: 'Dr. Jane',
        email: 'jane@hospital.org',
        roles: ['CLINICIAN'],
        tenant_id: 'tenant_hospital_a',
      },
      isAuthenticated: true,
      isLoading: false,
    });

    render(
      <ProtectedRoute>
        <div>Protected Content</div>
      </ProtectedRoute>
    );

    expect(screen.getByText('Protected Content')).toBeInTheDocument();
    expect(pushMock).not.toHaveBeenCalled();
  });

  it('renders loading state when session is loading', () => {
    useAuthStore.setState({
      token: null,
      user: null,
      isAuthenticated: false,
      isLoading: true,
    });

    render(
      <ProtectedRoute>
        <div>Protected Content</div>
      </ProtectedRoute>
    );

    expect(screen.getByText(/Authenticating Clinical Session/i)).toBeInTheDocument();
    expect(screen.queryByText('Protected Content')).not.toBeInTheDocument();
  });
});

