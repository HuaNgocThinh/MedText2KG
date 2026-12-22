import { create } from 'zustand';
import type { AuthenticatedUser, UserRole } from '@/types/auth';

interface AuthState {
  token: string | null;
  user: AuthenticatedUser | null;
  tenantId: string;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (token: string, user: AuthenticatedUser, tenantId?: string) => void;
  logout: () => void;
  setTenant: (tenantId: string) => void;
  setRole: (roleOrToken: string) => Promise<void>;
  hasRole: (...roles: readonly UserRole[]) => boolean;
  initializeAuth: () => Promise<void>;
}

const STORAGE_KEY_TOKEN = 'medtext2kg_auth_token';
const STORAGE_KEY_USER = 'medtext2kg_auth_user';
const STORAGE_KEY_TENANT = 'medtext2kg_auth_tenant';
const STORAGE_KEY_LOGGED_OUT = 'medtext2kg_logged_out';

const DEFAULT_DEMO_USER: AuthenticatedUser = {
  user_id: 'usr-physician-02',
  username: 'dr_physician_01',
  email: 'dr.physician01@hospital.org',
  roles: ['PHYSICIAN_REVIEWER', 'REVIEWER'],
  role: 'REVIEWER',
  tenant_id: 'default_tenant',
  is_active: true,
};

export const useAuthStore = create<AuthState>((set, get) => ({
  token: null,
  user: null,
  tenantId: '',
  isAuthenticated: false,
  isLoading: true,

  initializeAuth: async () => {
    if (typeof window === 'undefined') {
      set({ isLoading: false });
      return;
    }
    try {
      if (localStorage.getItem(STORAGE_KEY_LOGGED_OUT) === 'true') {
        set({
          token: null,
          user: null,
          isAuthenticated: false,
          isLoading: false,
        });
        return;
      }

      const storedToken = localStorage.getItem(STORAGE_KEY_TOKEN);
      const storedUserStr = localStorage.getItem(STORAGE_KEY_USER);
      const storedTenant = localStorage.getItem(STORAGE_KEY_TENANT);

      if (storedToken && storedUserStr) {
        const parsedUser = JSON.parse(storedUserStr) as AuthenticatedUser;
        const tenant = storedTenant || parsedUser.tenant_id || '';
        parsedUser.tenant_id = tenant;
        set({
          token: storedToken,
          user: parsedUser,
          tenantId: tenant,
          isAuthenticated: true,
          isLoading: false,
        });
        return;
      }

      const response = await fetch('/health');
      const health = response.ok ? await response.json() as { demo_mode?: boolean } : null;
      if (get().token || get().isAuthenticated) return;
      if (health?.demo_mode === true && localStorage.getItem(STORAGE_KEY_LOGGED_OUT) !== 'true') {
        set({
          token: 'test_token_physician',
          user: DEFAULT_DEMO_USER,
          tenantId: 'default_tenant',
          isAuthenticated: true,
          isLoading: false,
        });
        return;
      }
    } catch {
      // Ignore storage read errors
    }
    set({ isLoading: false });
  },

  login: (token: string, user: AuthenticatedUser, tenantId?: string) => {
    const activeTenant = tenantId || user.tenant_id || '';
    const userWithTenant: AuthenticatedUser = {
      ...user,
      tenant_id: activeTenant,
    };
    if (typeof window !== 'undefined') {
      try {
        localStorage.removeItem(STORAGE_KEY_LOGGED_OUT);
        localStorage.setItem(STORAGE_KEY_TOKEN, token);
        localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(userWithTenant));
        localStorage.setItem(STORAGE_KEY_TENANT, activeTenant);
      } catch {
        // Ignore storage write errors
      }
    }
    set({
      token,
      user: userWithTenant,
      tenantId: activeTenant,
      isAuthenticated: true,
      isLoading: false,
    });
  },

  logout: () => {
    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem(STORAGE_KEY_LOGGED_OUT, 'true');
        localStorage.removeItem(STORAGE_KEY_TOKEN);
        localStorage.removeItem(STORAGE_KEY_USER);
        localStorage.removeItem(STORAGE_KEY_TENANT);
      } catch {
        // Ignore storage remove errors
      }
    }
    set({
      token: null,
      user: null,
      tenantId: '',
      isAuthenticated: false,
      isLoading: false,
    });
  },

  setTenant: (tenantId: string) => {
    const { user } = get();
    const updatedUser = user ? { ...user, tenant_id: tenantId } : null;
    if (typeof window !== 'undefined') {
      try {
        localStorage.setItem(STORAGE_KEY_TENANT, tenantId);
        if (updatedUser) {
          localStorage.setItem(STORAGE_KEY_USER, JSON.stringify(updatedUser));
        }
      } catch {
        // Ignore storage write errors
      }
    }
    set({
      tenantId,
      user: updatedUser,
    });
  },

  setRole: async (roleOrToken: string) => {
    const { token, tenantId } = get();
    const roles: Record<string, string> = {
      test_token_physician: 'PHYSICIAN_REVIEWER',
      PHYSICIAN_REVIEWER: 'PHYSICIAN_REVIEWER',
      REVIEWER: 'REVIEWER',
      test_token_researcher: 'CLINICAL_RESEARCHER',
      CLINICAL_RESEARCHER: 'CLINICAL_RESEARCHER',
      CLINICIAN: 'CLINICIAN',
      test_token_admin: 'SYSTEM_ADMIN',
      SYSTEM_ADMIN: 'SYSTEM_ADMIN',
      test_token_auditor: 'AUDITOR',
      AUDITOR: 'AUDITOR',
    };
    const role = roles[roleOrToken];
    if (!role || !tenantId || tenantId.toUpperCase() === 'ALL') {
      throw new Error('Choose a valid role and a concrete tenant.');
    }
    const { authApi } = await import('@/services/api-client');
    const response = await authApi.getMockToken(role, tenantId);
    if (get().token !== token || get().tenantId !== tenantId) return;
    get().login(response.access_token, response.user, response.tenant_id);
  },


  hasRole: (...roles: readonly UserRole[]) => {
    const { user } = get();
    if (!user) {
      return false;
    }

    const assignedRoles: UserRole[] = [];
    if (Array.isArray(user.roles)) {
      assignedRoles.push(...user.roles);
    }
    if (user.role && !assignedRoles.includes(user.role)) {
      assignedRoles.push(user.role);
    }

    if (assignedRoles.length === 0) {
      return false;
    }

    // SYSTEM_ADMIN possesses superuser access across all features
    if (assignedRoles.includes('SYSTEM_ADMIN')) {
      return true;
    }

    return roles.some((targetRole) => {
      if (assignedRoles.includes(targetRole)) {
        return true;
      }
      // Backward compatibility aliases
      if (targetRole === 'CLINICIAN' && assignedRoles.includes('CLINICAL_RESEARCHER')) {
        return true;
      }
      if (targetRole === 'REVIEWER' && assignedRoles.includes('PHYSICIAN_REVIEWER')) {
        return true;
      }
      return false;
    });
  },
}));

