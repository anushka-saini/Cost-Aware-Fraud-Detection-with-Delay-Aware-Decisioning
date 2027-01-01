import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App'
import ServerGate from './components/ServerGate'
import './index.css'
import { ApiError } from './lib/api'
import { AuthProvider } from './lib/auth'
import { DatasetProvider } from './lib/dataset'
import { ToastProvider } from './lib/toast'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      refetchOnWindowFocus: false,
      // A wrong token or a missing record will not fix itself; a dropped connection might.
      retry: (failures, error) => !(error instanceof ApiError && error.status >= 400 && error.status < 500) && failures < 2,
    },
  },
})

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <ServerGate>
        <AuthProvider>
          <ToastProvider>
            <BrowserRouter>
              <DatasetProvider>
                <App />
              </DatasetProvider>
            </BrowserRouter>
          </ToastProvider>
        </AuthProvider>
      </ServerGate>
    </QueryClientProvider>
  </StrictMode>,
)
