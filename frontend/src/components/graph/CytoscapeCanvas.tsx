'use client';

import React, { useEffect, useRef } from 'react';
import cytoscape, { Core, ElementDefinition } from 'cytoscape';
import type {
  CytoscapeLayoutName,
  SelectedNodeDetail,
  SubgraphEdge,
  SubgraphNode,
} from '@/types/graph';

interface CytoscapeCanvasProps {
  nodes: readonly SubgraphNode[];
  edges: readonly SubgraphEdge[];
  layout?: CytoscapeLayoutName;
  onSelectNode?: (node: SelectedNodeDetail | null) => void;
  selectedNodeId?: string | null;
  className?: string;
}

export function CytoscapeCanvas({
  nodes,
  edges,
  layout = 'cose',
  onSelectNode,
  selectedNodeId,
  className = 'w-full h-full min-h-[500px]',
}: CytoscapeCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    // Build elements
    const elements: ElementDefinition[] = [
      ...nodes.map((n) => ({
        data: {
          id: n.id,
          name: n.name,
          label: n.label,
          canonical_id: n.canonical_id || 'UNRESOLVED',
          confidence_score: n.confidence_score,
          provenance_offsets: n.provenance_offsets,
          properties: n.properties || {},
        },
      })),
      ...edges.map((e, idx) => ({
        data: {
          id: `edge_${idx}_${e.source}_${e.target}`,
          source: e.source,
          target: e.target,
          label: e.relation_type,
          relation_type: e.relation_type,
          confidence: e.confidence,
          provenance_offsets: e.provenance_offsets,
        },
      })),
    ];

    // Initialize Cytoscape instance
    const cy = cytoscape({
      container: containerRef.current,
      elements,
      wheelSensitivity: 0.2,
      boxSelectionEnabled: false,
      style: [
        {
          selector: 'node',
          style: {
            content: 'data(name)',
            'font-size': '11px',
            'font-family': 'ui-sans-serif, system-ui, sans-serif',
            color: '#f8fafc',
            'text-valign': 'bottom',
            'text-margin-y': 6,
            'background-color': '#0284c7', // Default Sky Blue
            width: 38,
            height: 38,
            'border-width': 2,
            'border-color': '#38bdf8',
            'text-outline-width': 2,
            'text-outline-color': '#0f172a',
            'text-background-opacity': 0.7,
            'text-background-color': '#0f172a',
            'text-background-padding': '3px',
            'text-background-shape': 'roundrectangle',
          },
        },
        {
          selector: 'node[label = "Disease"], node[label = "Condition"], node[label = "Diagnosis"]',
          style: {
            'background-color': '#e11d48', // Rose
            'border-color': '#fb7185',
          },
        },
        {
          selector: 'node[label = "Symptom"], node[label = "Sign"], node[label = "Finding"]',
          style: {
            'background-color': '#d97706', // Amber
            'border-color': '#fbbf24',
          },
        },
        {
          selector: 'node[label = "Drug"], node[label = "Medication"], node[label = "Treatment"]',
          style: {
            'background-color': '#059669', // Emerald
            'border-color': '#34d399',
          },
        },
        {
          selector: 'node[label = "Procedure"], node[label = "Intervention"], node[label = "Surgery"]',
          style: {
            'background-color': '#2563eb', // Blue
            'border-color': '#60a5fa',
          },
        },
        {
          selector: 'node[label = "Anatomy"], node[label = "BodyPart"]',
          style: {
            'background-color': '#7c3aed', // Violet
            'border-color': '#a78bfa',
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-width': 4,
            'border-color': '#ffffff',
            'background-color': '#38bdf8',
          },
        },
        {
          selector: 'edge',
          style: {
            width: 2,
            'line-color': '#475569',
            'target-arrow-color': '#475569',
            'target-arrow-shape': 'triangle',
            'curve-style': 'bezier',
            label: 'data(label)',
            'font-size': '9px',
            'font-family': 'ui-sans-serif, system-ui, sans-serif',
            color: '#94a3b8',
            'text-rotation': 'autorotate',
            'text-background-opacity': 0.85,
            'text-background-color': '#0f172a',
            'text-background-padding': '2px',
            'text-background-shape': 'roundrectangle',
          },
        },
        {
          selector: 'edge:selected',
          style: {
            width: 3,
            'line-color': '#38bdf8',
            'target-arrow-color': '#38bdf8',
            color: '#38bdf8',
          },
        },
      ],
      layout: layout === 'cose'
        ? {
            name: 'cose',
            animate: false,
            padding: 30,
            nodeRepulsion: () => 8000,
            idealEdgeLength: () => 100,
            avoidOverlap: true,
          }
        : {
            name: layout,
            animate: false,
            padding: 30,
          },
    });

    cyRef.current = cy;

    if (typeof window !== 'undefined') {
      (window as any).state = {
        ...((window as any).state || {}),
        cy,
      };
    }

    // Node click handler
    cy.on('tap', 'node', (evt) => {
      const clickedNode = evt.target;
      const data = clickedNode.data();
      if (onSelectNode) {
        onSelectNode({
          id: data.id,
          name: data.name,
          label: data.label,
          canonical_id: data.canonical_id === 'UNRESOLVED' ? null : data.canonical_id,
          confidence_score: data.confidence_score,
          provenance_offsets: data.provenance_offsets || null,
          properties: data.properties || {},
        });
      }
    });

    // Background click handler to deselect
    cy.on('tap', (evt) => {
      if (evt.target === cy) {
        if (onSelectNode) {
          onSelectNode(null);
        }
      }
    });

    // Cleanup on unmount to prevent DOM memory leaks
    return () => {
      if (cyRef.current) {
        cyRef.current.destroy();
        cyRef.current = null;
      }
    };
  }, [nodes, edges, layout, onSelectNode]);

  // Handle programmatic selected node update
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;

    cy.nodes().unselect();
    if (selectedNodeId) {
      const targetNode = cy.getElementById(selectedNodeId);
      if (targetNode && targetNode.length > 0) {
        targetNode.select();
      }
    }
  }, [selectedNodeId]);

  return (
    <div className={`relative bg-slate-950 rounded-xl overflow-hidden border border-slate-800 ${className}`}>
      <div id="cy" ref={containerRef} className="w-full h-full min-h-[500px]" />
    </div>
  );
}
