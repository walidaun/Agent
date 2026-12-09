import { useState } from 'react'

import './App.css'
import { CurrentConversationProvider } from "./context/CurrentConversationContext";
import { useUser } from "./context/UserContext";
import MainWindow from './components/chat/MainWindow'
import Sidebar from './components/layout/Sidebar'
import LoginPage from './pages/LoginPage'


function App() {
  const { isAuthenticated, hydrated } = useUser();
  const [sidebarOpen, setSidebarOpen] = useState(true);

  if (!hydrated) return null;

  if (!isAuthenticated) {
    return <LoginPage />;
  }

  // Component Props
  const titleBarProps = {
    sidebarOpen,
    onSidebarOpen: () => setSidebarOpen(true),
  };


  return (
    <div className="flex h-screen w-screen flex-col">
      <div className="relative flex h-full w-full flex-row">
        <CurrentConversationProvider>
          {/* Left sidebar */}
          <div className={`
            h-full
            transition-all duration-300 overflow-hidden
            ${sidebarOpen ? "w-[270px]" : "w-0"}
          `}>
            <Sidebar onSidebarClose={() => setSidebarOpen(false)} />
          </div>

          {/* Main window area */}
          <div className="relative flex-1 bg-grey-100 h-full max-w-full flex-col">
            <MainWindow titleBarProps={titleBarProps} />
          </div>
        </CurrentConversationProvider>
      </div>
    </div>
  )
}

export default App
