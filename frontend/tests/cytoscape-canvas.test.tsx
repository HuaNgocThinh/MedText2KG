import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render } from '@testing-library/react';
import { CytoscapeCanvas } from '@/components/graph/CytoscapeCanvas';
import type { SubgraphEdge, SubgraphNode } from '@/types/graph';
import cytoscape from 'cytoscape';

vi.mock('cytoscape', () => {
  const mockDestroy = vi.fn();
  const mockOn = vi.fn();
  const mockNodes = vi.fn(() => ({ unselect: vi.fn() }));
  const mockGetElementById = vi.fn(() => ({ length: 1, select: vi.fn() }));

  const mockCyInstance = {
    destroy: mockDestroy,
    on: mockOn,
    nodes: mockNodes,
    getElementById: mockGetElementById,
  };

  const cyFn = vi.fn(() => mockCyInstance);
  return {
    default: cyFn,
  };
});

describe('CytoscapeCanvas Component', () => {
  const mockNodes: SubgraphNode[] = [
    {
      id: 'node-1',
      name: 'Bacterial Pneumonia',
      label: 'Disease',
      canonical_id: 'SNOMED:233604007',
      confidence_score: 0.98,
      provenance_offsets: [0, 19],
      properties: {},
    },
    {
      id: 'node-2',
      name: 'Ceftriaxone',
      label: 'Drug',
      canonical_id: 'RxNorm:20481',
      confidence_score: 0.95,
      provenance_offsets: [50, 61],
      properties: {},
    },
  ];

  const mockEdges: SubgraphEdge[] = [
    {
      source: 'node-2',
      target: 'node-1',
      relation_type: 'TREATS',
      confidence: 0.97,
      provenance_offsets: null,
    },
  ];

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('initializes cytoscape with elements, container, and layout options', () => {
    render(
      <CytoscapeCanvas
        nodes={mockNodes}
        edges={mockEdges}
        layout="cose"
      />
    );

    expect(cytoscape).toHaveBeenCalledTimes(1);
    const callArgs = (cytoscape as unknown as ReturnType<typeof vi.fn>).mock.calls[0][0];

    expect(callArgs).toBeDefined();
    expect(callArgs.container).toBeInstanceOf(HTMLDivElement);
    expect(callArgs.layout.name).toBe('cose');
    expect(callArgs.layout.padding).toBe(30);
    expect(callArgs.layout.avoidOverlap).toBe(true);
    expect(typeof callArgs.layout.nodeRepulsion).toBe('function');
    expect(callArgs.layout.nodeRepulsion()).toBe(8000);
    expect(typeof callArgs.layout.idealEdgeLength).toBe('function');
    expect(callArgs.layout.idealEdgeLength()).toBe(100);
    expect(callArgs.elements.length).toBe(3); // 2 nodes + 1 edge
    expect(callArgs.wheelSensitivity).toBe(0.2);
    expect(callArgs.boxSelectionEnabled).toBe(false);

    // Verify anti-collision text background label style
    const nodeStyle = callArgs.style.find((s: { selector: string }) => s.selector === 'node')?.style;
    expect(nodeStyle['text-background-opacity']).toBe(0.7);
    expect(nodeStyle['text-background-color']).toBe('#0f172a');
    expect(nodeStyle['text-background-padding']).toBe('3px');
  });

  it('calls cy.destroy() on unmount preventing DOM memory leaks', () => {
    const { unmount } = render(
      <CytoscapeCanvas
        nodes={mockNodes}
        edges={mockEdges}
      />
    );

    const cyInstance = (cytoscape as unknown as ReturnType<typeof vi.fn>).mock.results[0].value;
    expect(cyInstance.destroy).not.toHaveBeenCalled();

    unmount();

    expect(cyInstance.destroy).toHaveBeenCalledTimes(1);
  });

  it('attaches tap event listeners for node selection and canvas background deselect', () => {
    render(
      <CytoscapeCanvas
        nodes={mockNodes}
        edges={mockEdges}
      />
    );

    const cyInstance = (cytoscape as unknown as ReturnType<typeof vi.fn>).mock.results[0].value;
    expect(cyInstance.on).toHaveBeenCalledWith('tap', 'node', expect.any(Function));
    expect(cyInstance.on).toHaveBeenCalledWith('tap', expect.any(Function));
  });
});

