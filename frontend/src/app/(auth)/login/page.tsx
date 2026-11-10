'use client';

import React, { useState } from 'react';
import { useRouter } from 'next/navigation';
import {
  Activity,
  Building2,
  KeyRound,
  ShieldCheck,
  Stethoscope,
  ClipboardCheck,
  FileCheck2,
  Settings2,
  ArrowRight,
  AlertTriangle,
} from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import { PRESET_TENANTS, PRESET_USERS, type AuthPreset, type AuthenticatedUser, type UserRole } from '@/types/auth';
import { authApi } from '@/services/api-client';

export default function LoginPage() {
  const router = useRouter();
  const { login } = useAuthStore();
  const [selectedTenant, setSelectedTenant] = useState('tenant_hospital_a');
  const [customToken, setCustomToken] = useState('');
  const [customUsername, setCustomUsername] = useState('Enterprise_User');
  const [customRole, setCustomRole] = useState<UserRole>('CLINICIAN');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [sessionExpired, setSessionExpired] = useState(false);

  React.useEffect(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      if (params.get('session_expired') === 'true') {
        setSessionExpired(true);
      }
    }
  }, []);

  const handlePresetSelect = async (preset: AuthPreset) => {
    setIsSubmitting(true);
    setErrorMessage(null);
    try {
      let activeToken = preset.token;
      let activeUser: AuthenticatedUser = {
        ...preset.user,
        tenant_id: selectedTenant,
      };

      try {
        const mockAuth = await authApi.getMockToken(preset.role, selectedTenant);
        if (mockAuth?.access_token) {
          activeToken = mockAuth.access_token;
          if (mockAuth.user) {
            activeUser = {
              user_id: mockAuth.user.user_id || activeUser.user_id,
              username: mockAuth.user.username || activeUser.username,
              email: mockAuth.user.email || activeUser.email,
              roles: (mockAuth.user.roles as UserRole[]) || activeUser.roles,
              role: preset.role,
              tenant_id: selectedTenant,
              is_active: mockAuth.user.is_active ?? true,
            };
          }
        }
      } catch (err) {
        // Fallback gracefully to static mock token if endpoint unreachable
        console.warn('Mock token endpoint call failed, using static token fallback:', err);
      }

      login(activeToken, activeUser, selectedTenant);
      router.push('/workbench');
    } catch {
      setErrorMessage('Failed to establish enterprise session.');
      setIsSubmitting(false);
    }
  };

  const handleCustomLogin = (e: React.FormEvent) => {
    e.preventDefault();
    if (!customToken.trim()) {
      setErrorMessage('Please provide a valid JWT Bearer token.');
      return;
    }
    setIsSubmitting(true);
    setErrorMessage(null);

    const user = {
      user_id: `usr-${Date.now()}`,
      username: customUsername.trim() || 'Custom_Principal',
      email: `${customUsername.toLowerCase()}@hospital.org`,
      roles: [customRole],
      tenant_id: selectedTenant,
      is_active: true,
    };

    try {
      login(customToken.trim(), user, selectedTenant);
      router.push('/workbench');
    } catch {
      setErrorMessage('Invalid token payload format.');
      setIsSubmitting(false);
    }
  };

  const getPersonaIcon = (role: UserRole) => {
    switch (role) {
      case 'CLINICIAN':
        return <Stethoscope className="w-5 h-5 text-sky-400" />;
      case 'REVIEWER':
        return <ClipboardCheck className="w-5 h-5 text-amber-400" />;
      case 'AUDITOR':
        return <FileCheck2 className="w-5 h-5 text-emerald-400" />;
      case 'SYSTEM_ADMIN':
        return <Settings2 className="w-5 h-5 text-purple-400" />;
      default:
        return <ShieldCheck className="w-5 h-5 text-slate-400" />;
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 flex flex-col justify-center py-12 px-4 sm:px-6 lg:px-8">
      <div className="sm:mx-auto sm:w-full sm:max-w-2xl text-center space-y-3">
        <div className="inline-flex items-center space-x-3 bg-sky-500/10 border border-sky-500/30 px-3 py-1.5 rounded-full text-sky-400 text-xs font-mono">
          <Activity className="w-4 h-4 animate-pulse" />
          <span>Release 5 Enterprise Edition (OIDC & Multi-Tenancy)</span>
        </div>
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-100 sm:text-4xl">
          MedText2KG Workstation
        </h1>
        <p className="text-sm text-slate-400 max-w-lg mx-auto">
          Medical Ontology-Aware Text-to-Knowledge-Graph Pipeline with HIPAA De-Identification & Strict Tenant Isolation.
        </p>
      </div>

      <div className="mt-8 sm:mx-auto sm:w-full sm:max-w-2xl space-y-6">
        <div className="bg-slate-900 border border-slate-800 rounded-2xl p-6 sm:p-8 shadow-2xl space-y-6">
          {/* Tenant Selector */}
          <div className="space-y-2">
            <label className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center space-x-2">
              <Building2 className="w-4 h-4 text-sky-400" />
              <span>Select Healthcare Tenant / Organization</span>
            </label>
            <div id="tenant-select" data-testid="tenant-select" className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {PRESET_TENANTS.map((t) => {
                const isSelected = selectedTenant === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setSelectedTenant(t.id)}
                    className={`p-3 rounded-xl text-left border transition ${
                      isSelected
                        ? 'bg-sky-950/60 border-sky-500 text-sky-200'
                        : 'bg-slate-950/50 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
                    }`}
                  >
                    <div className="font-medium text-xs text-slate-200">{t.name}</div>
                    <div className="text-[10px] text-slate-400 mt-0.5 line-clamp-2">{t.description}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {sessionExpired && (
            <div
              id="session-expired-banner"
              className="p-3 rounded-lg bg-amber-950/60 border border-amber-800/80 text-amber-300 text-xs flex items-center space-x-2"
            >
              <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
              <span>Your enterprise session has expired. Please sign in again to continue.</span>
            </div>
          )}

          {errorMessage && (
            <div className="p-3 rounded-lg bg-rose-950/50 border border-rose-800/80 text-rose-300 text-xs">
              {errorMessage}
            </div>
          )}

          {/* Quick Mock OIDC Personas */}
          <div className="space-y-3">
            <label className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center space-x-2">
              <ShieldCheck className="w-4 h-4 text-sky-400" />
              <span>Sign In with Enterprise Role (Quick Mock OIDC)</span>
            </label>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {PRESET_USERS.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  disabled={isSubmitting}
                  onClick={() => handlePresetSelect(preset)}
                  className="p-3.5 rounded-xl bg-slate-950/60 border border-slate-800 hover:border-sky-500/50 hover:bg-slate-800/50 transition flex items-center justify-between text-left group"
                >
                  <div className="flex items-start space-x-3">
                    <div className="p-2 rounded-lg bg-slate-900 border border-slate-800 group-hover:border-slate-700 transition">
                      {getPersonaIcon(preset.role)}
                    </div>
                    <div>
                      <div className="text-xs font-semibold text-slate-200 group-hover:text-sky-300 transition">
                        {preset.label}
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5 line-clamp-1">
                        {preset.description}
                      </div>
                      <div className="text-[10px] font-mono text-slate-400 mt-1">
                        Token: {preset.token}
                      </div>
                    </div>
                  </div>
                  <ArrowRight className="w-4 h-4 text-slate-400 group-hover:text-sky-400 group-hover:translate-x-0.5 transition shrink-0 ml-2" />
                </button>
              ))}
            </div>
          </div>

          {/* Manual JWT Option Divider */}
          <div className="relative my-4">
            <div className="absolute inset-0 flex items-center">
              <div className="w-full border-t border-slate-800" />
            </div>
            <div className="relative flex justify-center text-xs">
              <span className="px-3 bg-slate-900 text-slate-400 uppercase tracking-widest font-mono text-[10px]">
                Or Authenticate with Custom Bearer JWT
              </span>
            </div>
          </div>

          {/* Custom Bearer Form */}
          <form onSubmit={handleCustomLogin} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-medium text-slate-400 mb-1">Username / Subject</label>
                <input
                  type="text"
                  value={customUsername}
                  onChange={(e) => setCustomUsername(e.target.value)}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-200 focus:outline-none focus:border-sky-500"
                  placeholder="e.g. dr_smith"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-400 mb-1">Target RBAC Role</label>
                <select
                  value={customRole}
                  onChange={(e) => setCustomRole(e.target.value as UserRole)}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs text-slate-200 focus:outline-none focus:border-sky-500"
                >
                  <option value="CLINICIAN">CLINICIAN</option>
                  <option value="REVIEWER">REVIEWER</option>
                  <option value="AUDITOR">AUDITOR</option>
                  <option value="SYSTEM_ADMIN">SYSTEM_ADMIN</option>
                </select>
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-400 mb-1 flex items-center space-x-1.5">
                <KeyRound className="w-3.5 h-3.5 text-sky-400" />
                <span>Bearer JWT Token</span>
              </label>
              <textarea
                rows={2}
                value={customToken}
                onChange={(e) => setCustomToken(e.target.value)}
                placeholder="Paste RS256 / HS256 JWT string or static token (e.g. test_token_researcher)..."
                className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs font-mono text-slate-200 focus:outline-none focus:border-sky-500"
              />
            </div>

            <button
              type="submit"
              disabled={isSubmitting}
              className="w-full py-2.5 px-4 bg-sky-600 hover:bg-sky-500 text-white rounded-lg font-medium text-xs shadow transition flex items-center justify-center space-x-2"
            >
              <span>Authenticate & Launch Workstation</span>
            </button>
          </form>
        </div>

        {/* Security Compliance Notice */}
        <div className="text-center text-xs text-slate-400 space-y-1">
          <p>Protected by Enterprise RBAC & HIPAA Safe Harbor De-Identification Controls.</p>
          <p className="font-mono text-[11px] text-slate-400">All session transactions are recorded in the immutable audit trail.</p>
        </div>
      </div>
    </div>
  );
}

