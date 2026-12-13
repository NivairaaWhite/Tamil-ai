/* Kolam generator.
 *
 * A pulli (dot) kolam is built from the standard tile model of sikku kolams: dots sit on a
 * square lattice, and every cell between four dots gets one of three tiles that all connect the
 * midpoints of the cell's four edges:
 *   X  two strands cross straight through the cell
 *   A  two arcs, one around the NE dot and one around the SW dot
 *   B  two arcs, one around the NW dot and one around the SE dot
 * Strands continue across cell edges, and caps around the outer dots close every strand into a
 * loop. The finished lattice is rotated 45 degrees, which gives the usual diamond silhouette.
 */
(function (root) {
  'use strict';
  var SVGNS = 'http://www.w3.org/2000/svg';

  function flip(t) { return t === 'X' ? 'X' : (t === 'A' ? 'B' : 'A'); }

  /* Fill an n x n grid (n even) from its top-left quadrant using 90-degree rotational symmetry. */
  function buildTiles(n, quad) {
    var h = n / 2, T = [], r, c, k;
    for (r = 0; r < n; r++) T.push(new Array(n).fill('X'));
    for (r = 0; r < h; r++) {
      for (c = 0; c < h; c++) {
        var rr = r, cc = c, tile = quad[r][c];
        for (k = 0; k < 4; k++) {
          T[rr][cc] = tile;
          var nr = cc, nc = n - 1 - rr;
          rr = nr; cc = nc; tile = flip(tile);
        }
      }
    }
    return T;
  }

  /* SVG arc of radius .5 around `center` from p to q. `long` selects the 270-degree cap. */
  function arc(p, q, center, sweep, large) {
    if (sweep === undefined) {
      var ax = p[0] - center[0], ay = p[1] - center[1], bx = q[0] - center[0], by = q[1] - center[1];
      sweep = (ax * by - ay * bx) > 0 ? 1 : 0;
    }
    return 'M' + p[0] + ' ' + p[1] + 'A.5 .5 0 ' + (large ? 1 : 0) + ' ' + sweep + ' ' + q[0] + ' ' + q[1];
  }

  /* Every stroke of the kolam as {d, x, y}: SVG path data and its centre (for stagger order). */
  function strokes(n, tiles) {
    var out = [], r, c, i;
    function add(d, x, y) { out.push({ d: d, x: x, y: y }); }
    for (r = 0; r < n; r++) {
      for (c = 0; c < n; c++) {
        var N = [c + .5, r], S = [c + .5, r + 1], W = [c, r + .5], E = [c + 1, r + .5];
        var cx = c + .5, cy = r + .5, t = tiles[r][c];
        if (t === 'X') {
          add('M' + N[0] + ' ' + N[1] + 'L' + S[0] + ' ' + S[1], cx, cy);
          add('M' + W[0] + ' ' + W[1] + 'L' + E[0] + ' ' + E[1], cx, cy);
        } else if (t === 'A') {
          add(arc(N, E, [c + 1, r]), cx, cy);
          add(arc(S, W, [c, r + 1]), cx, cy);
        } else {
          add(arc(N, W, [c, r]), cx, cy);
          add(arc(S, E, [c + 1, r + 1]), cx, cy);
        }
      }
    }
    for (i = 0; i < n - 1; i++) {                       // caps between neighbouring edge midpoints
      add(arc([i + .5, 0], [i + 1.5, 0], [i + 1, 0], 1), i + 1, 0);
      add(arc([i + .5, n], [i + 1.5, n], [i + 1, n], 0), i + 1, n);
      add(arc([0, i + .5], [0, i + 1.5], [0, i + 1], 0), 0, i + 1);
      add(arc([n, i + .5], [n, i + 1.5], [n, i + 1], 1), n, i + 1);
    }
    add(arc([.5, 0], [0, .5], [0, 0], 0, true), 0, 0);                    // 270-degree corner caps
    add(arc([n - .5, 0], [n, .5], [n, 0], 1, true), n, 0);
    add(arc([n, n - .5], [n - .5, n], [n, n], 1, true), n, n);
    add(arc([0, n - .5], [.5, n], [0, n], 0, true), 0, n);
    return out;
  }

  function node(name, attrs) {
    var el = document.createElementNS(SVGNS, name);
    for (var k in attrs) el.setAttribute(k, attrs[k]);
    return el;
  }

  /* kolam(n, quad, opts) -> <svg>.  opts: px (rendered size), line (stroke px), dot (dot radius px),
   * cls (class on svg), order ('radial' | 'none'), maxDelay (seconds of stagger across the pattern). */
  function kolam(n, quad, opts) {
    opts = opts || {};
    var px = opts.px || 200, linePx = opts.line || 2.2, dotPx = opts.dot || 2.6;
    var half = (n / 2) * Math.SQRT2 + 0.75, size = half * 2, unit = px / size;
    var svg = node('svg', { viewBox: -half + ' ' + -half + ' ' + size + ' ' + size, width: px, height: px,
                            'aria-hidden': 'true', focusable: 'false' });
    svg.setAttribute('class', 'kolam ' + (opts.cls || ''));
    var rot = node('g', { transform: 'rotate(45)' });
    var grid = node('g', { transform: 'translate(' + (-n / 2) + ' ' + (-n / 2) + ')' });
    var lines = node('g', { fill: 'none', stroke: 'currentColor', 'stroke-width': linePx / unit,
                            'stroke-linecap': 'round' });
    var dots = node('g', { fill: 'currentColor', class: 'kolam-dots' });
    var list = strokes(n, buildTiles(n, quad)), maxD = 0, i, d;
    list.forEach(function (s) {
      s.dist = Math.hypot(s.x - n / 2, s.y - n / 2);
      if (s.dist > maxD) maxD = s.dist;
    });
    var span = opts.maxDelay === undefined ? 0.9 : opts.maxDelay;
    list.forEach(function (s) {
      var p = node('path', { d: s.d, pathLength: 1 });
      p.setAttribute('class', 'kolam-stroke');
      p.style.setProperty('--d', (maxD ? (s.dist / maxD) * span : 0).toFixed(3) + 's');
      lines.appendChild(p);
    });
    for (var r = 0; r <= n; r++) for (var c = 0; c <= n; c++) {
      dots.appendChild(node('circle', { cx: c, cy: r, r: dotPx / unit }));
    }
    grid.appendChild(lines); grid.appendChild(dots); rot.appendChild(grid); svg.appendChild(rot);
    return svg;
  }

  root.Kolam = { kolam: kolam, buildTiles: buildTiles, strokes: strokes,
                 HERO: [['A', 'B'], ['B', 'X']], MINI: [['A']] };
})(window);
