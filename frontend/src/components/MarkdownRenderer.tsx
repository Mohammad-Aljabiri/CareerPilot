import React, { useMemo } from 'react';
import { marked, type MarkedOptions } from 'marked';
import DOMPurify from 'dompurify';

interface MarkdownRendererProps {
  content: string;
  onSelectCitation?: (index: number) => void;
  onHoverCitation?: (index: number | null) => void;
  highlightedCitation?: number | null;
  className?: string;
}

export const MarkdownRenderer: React.FC<MarkdownRendererProps> = ({
  content,
  onSelectCitation,
  onHoverCitation,
  highlightedCitation,
  className = '',
}) => {
  // Configure marked for clean, predictable HTML
  const rawHtml = useMemo(() => {
    if (!content) return '';

    // Custom marked renderer to clean up styling
    const renderer = new marked.Renderer();

    // Transform citations like [1], [2], [1, 2] into interactive HTML tokens
    // We replace them with special data attributes before or after parsing
    const markedOptions: MarkedOptions = {
      breaks: true,
      gfm: true,
      renderer,
      async: false,
    };

    const parsed = marked.parse(content, markedOptions) as string;

    // Sanitize HTML securely
    const clean = DOMPurify.sanitize(parsed, {
      ALLOWED_TAGS: [
        'p', 'h1', 'h2', 'h3', 'h4', 'ul', 'ol', 'li', 'strong', 'em', 'b', 'i',
        'code', 'pre', 'blockquote', 'hr', 'a', 'span', 'br',
      ],
      ALLOWED_ATTR: ['href', 'target', 'rel', 'class', 'id'],
    });

    return clean;
  }, [content]);

  // Click handler delegation for interactive citation chips
  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    const button = target.closest('button[data-cite-index]');
    if (button) {
      e.preventDefault();
      const citeIndex = Number(button.getAttribute('data-cite-index'));
      if (!isNaN(citeIndex) && onSelectCitation) {
        onSelectCitation(citeIndex);
      }
    }
  };

  const handleMouseOver = (e: React.MouseEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    const button = target.closest('button[data-cite-index]');
    if (button && onHoverCitation) {
      const citeIndex = Number(button.getAttribute('data-cite-index'));
      if (!isNaN(citeIndex)) {
        onHoverCitation(citeIndex);
      }
    }
  };

  const handleMouseOut = (e: React.MouseEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement;
    const button = target.closest('button[data-cite-index]');
    if (button && onHoverCitation) {
      onHoverCitation(null);
    }
  };

  // Convert raw citation brackets `[1]`, `[2, 3]` into clickable HTML chips
  const htmlWithChips = useMemo(() => {
    if (!rawHtml) return '';

    // Regex matches [1], [2], [1, 3], etc., and consumes any awkward space before trailing punctuation
    return rawHtml.replace(/\s*\[(\d+(?:\s*,\s*\d+)*)\]\s*(?=[,.:;?!]|$)/g, (_match, numsStr) => {
      const nums = numsStr.split(',').map((n: string) => n.trim());
      const chipButtons = nums
        .map((num: string) => {
          const numInt = parseInt(num, 10);
          const isHighlighted = highlightedCitation === numInt;
          return `<button type="button" data-cite-index="${numInt}" class="citation-chip ${
            isHighlighted ? 'is-active' : ''
          }" title="View source [${numInt}]">[${numInt}]</button>`;
        })
        .join('');
      return `<span class="citation-chip-group inline-flex items-baseline gap-1 ml-1 align-baseline">${chipButtons}</span>`;
    });
  }, [rawHtml, highlightedCitation]);

  return (
    <div
      onClick={handleClick}
      onMouseOver={handleMouseOver}
      onMouseOut={handleMouseOut}
      dangerouslySetInnerHTML={{ __html: htmlWithChips }}
      className={`prose-careerpilot ${className}`}
    />
  );
};
