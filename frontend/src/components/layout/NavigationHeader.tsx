'use client';

import React, { useState, useRef, useEffect } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { Building2, LogOut, Activity, UserCog, User, ChevronDown } from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import { PRESET_TENANTS } from '@/types/auth';
import { useQuery } from '@tanstack/react-query';
import { runtimeApi } from '@/services/api-client';

export function NavigationHeader() {
  const router = useRouter();
  const { user, token, tenantId, setTenant, setRole, logout } = useAuthStore();
  const [isProfileOpen, setIsProfileOpen] = useState(false);
  const [roleError, setRoleError] = useState<string | null>(null);
  const [isSwitchingRole, setIsSwitchingRole] = useState(false);
  const { data: readiness, error: readinessError } = useQuery({
    queryKey: ['runtime-readiness'],
    queryFn: ({ signal }) => runtimeApi.getReadiness(signal),
    refetchInterval: 30000,
    retry: false,
  });
  const dropdownRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    function handleClickOutside(event: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target as Node)) {
        setIsProfileOpen(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleLogout = () => {
    setIsProfileOpen(false);
    logout();
    router.push('/login');
  };

  const getRoleSelectValue = () => {
    if (
      token === 'test_token_researcher' ||
      user?.roles?.includes('CLINICAL_RESEARCHER') ||
      (user?.roles?.includes('CLINICIAN') && !user?.roles?.includes('REVIEWER'))
    ) {
      return 'test_token_researcher';
    }
    if (token === 'test_token_admin' || user?.roles?.includes('SYSTEM_ADMIN')) {
      return 'test_token_admin';
    }
    return 'test_token_physician';
  };

  const getReviewerBadgeLabel = () => {
    const sel = getRoleSelectValue();
    if (sel === 'test_token_researcher') return 'Reviewer: RESEARCHER';
    if (sel === 'test_token_admin') return 'Reviewer: ADMIN';
    return 'Reviewer: PHYSICIAN';
  };

  const getDisplayRole = () => user?.roles?.[0] || user?.role || 'UNASSIGNED';

  const getRoleBadgeColor = (role?: string) => {
    switch (role) {
      case 'SYSTEM_ADMIN':
        return 'bg-purple-900/60 text-purple-300 border-purple-500/40';
      case 'REVIEWER':
      case 'PHYSICIAN_REVIEWER':
      case 'PHYSICIAN':
        return 'bg-amber-900/60 text-amber-300 border-amber-500/40';
      case 'AUDITOR':
        return 'bg-emerald-900/60 text-emerald-300 border-emerald-500/40';
      default:
        return 'bg-blue-900/60 text-blue-300 border-blue-500/40';
    }
  };

  return (
    <header id="navigation-header" className="h-16 w-full max-w-full bg-slate-900 border-b border-slate-800 px-3 sm:px-6 flex items-center justify-between z-30 shrink-0 overflow-visible relative">
      {/* Brand Identity */}
      <div className="flex items-center space-x-2 sm:space-x-3 shrink-0">
        <Link href="/workbench" className="flex items-center space-x-2 sm:space-x-2.5 group">
          <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-lg bg-sky-500/10 border border-sky-500/30 flex items-center justify-center text-sky-400 group-hover:bg-sky-500/20 transition shrink-0">
            <Activity className="w-4 h-4 sm:w-5 sm:h-5" />
          </div>
          <div>
            <div className="flex items-center space-x-1.5 sm:space-x-2">
              <span className="font-semibold text-slate-100 tracking-tight text-sm sm:text-base">MedText2KG</span>
              <span className="hidden sm:inline-block text-[10px] uppercase font-mono px-1.5 py-0.5 rounded bg-sky-950 text-sky-400 border border-sky-800">
                Enterprise
              </span>
            </div>
            <p className="text-xs text-slate-400 hidden sm:block">Clinical Knowledge Graph Workstation</p>
          </div>
        </Link>
      </div>

      {/* System Health Telemetry Bar */}
      <div
        id="health-bar"
        className="hidden md:flex items-center space-x-2 px-3 py-1 bg-slate-950/70 border border-slate-800 rounded-full text-xs font-mono"
        title={readiness?.timestamp ? `Backend readiness checked at ${readiness.timestamp}` : 'Backend readiness has not been confirmed'}
      >
        <span className={`w-2 h-2 rounded-full ${readiness?.status === 'ready' && !readinessError ? 'bg-emerald-400' : 'bg-amber-400'}`}></span>
        <span className="text-slate-300 text-[11px] font-medium">
          {readinessError ? 'Readiness unavailable' : readiness?.status === 'ready' ? 'Neo4j / Redis connected' : 'Checking connectivity'}
        </span>
      </div>

      {/* Center / Right Controls: Multi-Tenant Switcher & Unified User Profile Dropdown */}
      <div className="flex items-center space-x-2 sm:space-x-3 shrink-0">
        {/* Multi-Tenant Switcher */}
        <div className="flex items-center space-x-1.5 sm:space-x-2 bg-slate-800/80 px-2 sm:px-3 py-1.5 rounded-lg border border-slate-700/80 text-xs">
          <Building2 className="w-3.5 h-3.5 sm:w-4 sm:h-4 text-slate-400 shrink-0" />
          <label htmlFor="tenant-select" className="text-slate-400 hidden md:inline">Tenant:</label>
          <select
            id="tenant-select"
            value={tenantId}
            onChange={(e) => setTenant(e.target.value)}
            className="bg-transparent text-slate-200 font-medium focus:outline-none cursor-pointer max-w-[85px] sm:max-w-none truncate text-xs"
          >
            {!PRESET_TENANTS.some((t) => t.id === tenantId) && (
              <option value={tenantId} className="bg-slate-800 text-slate-200">{tenantId}</option>
            )}
            {PRESET_TENANTS.map((t) => (
              <option key={t.id} value={t.id} className="bg-slate-800 text-slate-200">
                {t.name}
              </option>
            ))}
          </select>
        </div>

        {/* Unified User Profile Dropdown */}
        <div ref={dropdownRef} className="relative">
          <button
            id="user-profile-button"
            data-testid="user-profile-button"
            type="button"
            onClick={() => setIsProfileOpen((prev) => !prev)}
            aria-expanded={isProfileOpen}
            aria-haspopup="true"
            className="flex items-center space-x-2 bg-slate-800/70 hover:bg-slate-800 border border-slate-700/80 hover:border-slate-600 rounded-lg px-2.5 py-1.5 text-xs transition cursor-pointer"
          >
            <div className="w-6 h-6 rounded-full bg-sky-500/10 border border-sky-500/30 flex items-center justify-center text-sky-400 shrink-0">
              <User className="w-3.5 h-3.5" />
            </div>
            <span id="user-username-display" className="font-medium text-slate-200 text-xs hidden sm:inline max-w-[130px] truncate">
              {user?.username || 'Unknown user'}
            </span>
            <span
              id="active-role-badge"
              className={`px-1.5 py-0.5 rounded text-[10px] font-mono border ${getRoleBadgeColor(
                getDisplayRole()
              )}`}
            >
              {getDisplayRole()}
            </span>
            <ChevronDown
              className={`w-3.5 h-3.5 text-slate-400 transition-transform duration-200 ${
                isProfileOpen ? 'rotate-180 text-sky-400' : ''
              }`}
            />
          </button>

          {/* Hidden/Attached Active Reviewer Badge for E2E Test Compatibility */}
          <span id="active-reviewer-badge" className="sr-only">
            {getReviewerBadgeLabel()}
          </span>

          {/* Profile Dropdown Menu */}
          {isProfileOpen && (
            <div
              id="user-profile-menu"
              className="absolute right-0 mt-2 w-64 bg-slate-900 border border-slate-700/90 rounded-xl shadow-2xl p-3 z-50 space-y-3"
            >
              {/* User Email & Account Details */}
              <div className="border-b border-slate-800 pb-2.5">
                <div className="text-xs font-semibold text-slate-200">{user?.username || 'Unknown user'}</div>
                <div className="text-[11px] text-slate-400 truncate">{user?.email || 'Email unavailable'}</div>
                <div className="mt-1.5 flex items-center space-x-1.5 text-[10px] text-emerald-400">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
                  <span>{readiness?.demo_mode ? 'Demo session' : 'Authenticated session'}</span>
                </div>
              </div>

              {readiness?.demo_mode && !readinessError && <div className="space-y-1.5">
                <label htmlFor="role-select" className="text-[11px] font-medium text-slate-400 flex items-center space-x-1.5">
                  <UserCog className="w-3.5 h-3.5 text-slate-400" />
                  <span>Clinical Role Switcher:</span>
                </label>
                <select
                  id="role-select"
                  data-testid="role-select"
                  value={getRoleSelectValue()}
                  disabled={isSwitchingRole}
                  onChange={(e) => {
                    setRoleError(null);
                    setIsSwitchingRole(true);
                    void setRole(e.target.value)
                      .catch((error: unknown) => setRoleError(error instanceof Error ? error.message : 'Role switch failed.'))
                      .finally(() => setIsSwitchingRole(false));
                  }}
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1.5 text-slate-200 text-xs font-medium focus:outline-none focus:border-sky-500 cursor-pointer"
                  aria-label="Active Clinical Role"
                >
                  <option value="test_token_physician" className="bg-slate-900 text-slate-200">Physician Reviewer</option>
                  <option value="test_token_researcher" className="bg-slate-900 text-slate-200">Clinical Researcher</option>
                  <option value="test_token_admin" className="bg-slate-900 text-slate-200">System Admin</option>
                </select>
                {roleError && <p role="alert" className="text-xs text-rose-300">{roleError}</p>}
              </div>}

              {/* Sign Out Action Button */}
              <div className="pt-2 border-t border-slate-800">
                <button
                  id="btn-sign-out"
                  data-testid="btn-sign-out"
                  type="button"
                  onClick={handleLogout}
                  title="Sign out of Clinical Workstation"
                  className="w-full py-2 px-3 bg-rose-950/40 hover:bg-rose-900/60 text-rose-300 hover:text-rose-100 rounded-lg border border-rose-800/60 transition flex items-center justify-center space-x-2 text-xs font-medium cursor-pointer"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Sign Out</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
