/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React from 'react';
import { FluentShell } from './components/layout/FluentShell';
import { AeroTowerProvider, useAeroTower } from './context/AeroTowerContext';
import { GisDashboardPage } from './pages/GisDashboardPage';
import { OperatorsRegistryPage } from './pages/OperatorsRegistryPage';
import { SyncPipelinePage } from './pages/SyncPipelinePage';
import { TowerManagementPage } from './pages/TowerManagementPage';
import { TowerTwinPage } from './pages/TowerTwinPage';

const ActivePageRouter: React.FC = () => {
  const { route } = useAeroTower();

  switch (route) {
    case 'dashboard':
      return <GisDashboardPage />;
    case 'tower-twin':
      return <TowerTwinPage />;
    case 'towers':
      return <TowerManagementPage />;
    case 'operators':
      return <OperatorsRegistryPage />;
    case 'sync-pipeline':
      return <SyncPipelinePage />;
    default:
      return <GisDashboardPage />;
  }
};

export default function App() {
  return (
    <AeroTowerProvider>
      <FluentShell>
        <ActivePageRouter />
      </FluentShell>
    </AeroTowerProvider>
  );
}
