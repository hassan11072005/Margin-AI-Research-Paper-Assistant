export function HeroDoodle() {
  return (
    <svg
      className="hero-doodle"
      viewBox="0 0 520 430"
      role="img"
      aria-labelledby="hero-doodle-title"
    >
      <title id="hero-doodle-title">
        A hand-drawn research paper covered in notes, with a magnifying glass highlighting a cited
        answer and sticky notes asking about the method and results.
      </title>
      <defs>
        <clipPath id="hero-lens-clip">
          <circle cx="388" cy="248" r="60" />
        </clipPath>
      </defs>

      {/* warm backdrop shape and loose doodles */}
      <path
        d="M62 58c58-42 130-42 190-24 74 22 152 18 204 64 54 48 52 126 24 184-34 70-112 100-190 104-84 4-168-6-220-62C16 270 8 178 26 118c8-26 18-44 36-60z"
        fill="#FFE4C4"
        opacity=".55"
      />
      <path
        d="M372 44c46 4 88 32 100 72"
        fill="none"
        stroke="#1F2D36"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeDasharray="2 11"
        opacity=".55"
      />
      <path d="M478 76c2 10 2 20 0 30M463 91c10-2 20-2 30 0" stroke="#C3471F" strokeWidth="3" strokeLinecap="round" />
      <path
        d="M34 210c10 5 10 16 1 21-8 4-14-4-8-9 5-4 12 1 8 7"
        stroke="#1F2D36"
        strokeWidth="2.2"
        strokeLinecap="round"
        fill="none"
        opacity=".65"
      />
      <path
        d="M492 184c-3 8-1 15 4 21M500 184c-3 8-1 15 4 21"
        stroke="#1F2D36"
        strokeWidth="2.2"
        strokeLinecap="round"
        fill="none"
        opacity=".6"
      />

      {/* main paper sheet */}
      <g transform="rotate(-3 260 205)">
        <path
          d="M142 70Q260 58 380 66Q392 210 386 348Q260 360 132 348Q122 205 142 70Z"
          fill="#FFFCF5"
          stroke="#22313A"
          strokeWidth="3"
          strokeLinejoin="round"
        />
        <path d="M150 81Q260 73 370 79" fill="none" stroke="#22313A" strokeWidth="1.5" opacity=".18" />

        {/* washi tape */}
        <g transform="rotate(4 256 62)">
          <path d="M210 49l92-3 3 26-93 3z" fill="#FFD966" opacity=".92" />
          <path
            d="M212 52l88-3M214 73l88-3"
            stroke="#22313A"
            strokeWidth="1.4"
            opacity=".22"
            strokeDasharray="3 4"
          />
        </g>

        {/* category badge and title squiggles */}
        <rect x="154" y="96" width="64" height="25" rx="12.5" fill="#FCE7DF" stroke="#22313A" strokeWidth="1.8" />
        <text x="186" y="113" textAnchor="middle" className="hd-hand" fontSize="15" fill="#A63A17">
          cs.CL
        </text>
        <circle cx="346" cy="108" r="5" fill="#C3471F" />
        <path
          d="M346 94v-8M346 130v-8M332 108h-8M368 108h-8"
          stroke="#C3471F"
          strokeWidth="2.2"
          strokeLinecap="round"
        />
        <path d="M154 140Q250 134 366 139" fill="none" stroke="#22313A" strokeWidth="4" strokeLinecap="round" />
        <path
          d="M154 156Q224 151 310 155"
          fill="none"
          stroke="#22313A"
          strokeWidth="3"
          strokeLinecap="round"
          opacity=".7"
        />

        {/* highlighted section lines */}
        <rect x="150" y="176" width="96" height="12" rx="6" fill="#FFD966" opacity=".72" />
        <path d="M154 187Q244 183 340 187" fill="none" stroke="#22313A" strokeWidth="2" strokeLinecap="round" />
        <path
          d="M154 203Q214 199 286 203"
          fill="none"
          stroke="#22313A"
          strokeWidth="2"
          strokeLinecap="round"
          opacity=".42"
        />
        <rect x="150" y="222" width="64" height="11" rx="5.5" fill="#BFE2CF" opacity=".95" />
        <path d="M154 232Q232 228 322 232" fill="none" stroke="#22313A" strokeWidth="2" strokeLinecap="round" />
        <path
          d="M154 248Q220 244 280 248"
          fill="none"
          stroke="#22313A"
          strokeWidth="2"
          strokeLinecap="round"
          opacity=".42"
        />

        {/* growing bar chart */}
        <g transform="translate(156 284)">
          <path d="M0 52L0 0M0 52L108 52" fill="none" stroke="#22313A" strokeWidth="2" strokeLinecap="round" />
          <rect x="11" y="34" width="13" height="18" fill="#BFE2CF" stroke="#22313A" strokeWidth="2" />
          <rect x="34" y="24" width="13" height="28" fill="#C5DDF1" stroke="#22313A" strokeWidth="2" />
          <rect x="57" y="13" width="13" height="39" fill="#FFD966" stroke="#22313A" strokeWidth="2" />
          <path
            d="M80 27C86 22 92 17 99 11M90 10l10 1-1 10"
            fill="none"
            stroke="#C3471F"
            strokeWidth="2.8"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </g>
        <path
          d="M282 292Q318 288 352 292M282 306Q310 302 336 306M282 320Q314 316 344 320"
          fill="none"
          stroke="#22313A"
          strokeWidth="2"
          strokeLinecap="round"
          opacity=".35"
        />
        <path d="M156 360Q250 355 348 359" fill="none" stroke="#22313A" strokeWidth="1.6" opacity=".22" />
      </g>

      {/* sticky note: method? */}
      <g transform="rotate(-7 86 106)">
        <path
          d="M24 64c38-5 78-5 116-2 5 30 4 60 0 88-38 5-77 5-116 1-5-29-5-58 0-87z"
          fill="#FFD966"
          stroke="#22313A"
          strokeWidth="2.8"
          strokeLinejoin="round"
        />
        <path d="M42 60l76-2 2 20-77 2z" fill="#FFF3B8" opacity=".8" transform="rotate(-3 80 68)" />
        <text x="82" y="111" textAnchor="middle" className="hd-script">
          method?
        </text>
        <path
          d="M46 123c22 4 48 4 74-1"
          fill="none"
          stroke="#C3471F"
          strokeWidth="2.6"
          strokeLinecap="round"
        />
      </g>

      {/* sticky note: results! */}
      <g transform="rotate(5 432 116)">
        <path
          d="M376 80c35-4 70-4 106 0 4 24 3 48 0 72-36 4-71 4-107 0-4-24-4-48 1-72z"
          fill="#BFE2CF"
          stroke="#22313A"
          strokeWidth="2.8"
          strokeLinejoin="round"
        />
        <text x="430" y="123" textAnchor="middle" className="hd-script">
          results!
        </text>
        <path
          d="M402 134c18 3 37 3 56 0"
          fill="none"
          stroke="#22313A"
          strokeWidth="2.2"
          strokeLinecap="round"
          opacity=".55"
        />
      </g>

      {/* magnifying glass */}
      <g>
        <path d="M436 297L492 360" stroke="#22313A" strokeWidth="20" strokeLinecap="round" />
        <path d="M456 319L490 357" stroke="#C3471F" strokeWidth="12" strokeLinecap="round" />
        <circle cx="388" cy="248" r="68" fill="#FFF5C8" fillOpacity=".86" stroke="#22313A" strokeWidth="8" />
        <circle cx="388" cy="248" r="59" fill="none" stroke="#22313A" strokeWidth="1.8" opacity=".25" />
        <g clipPath="url(#hero-lens-clip)">
          <path d="M338 226Q388 222 438 226" fill="none" stroke="#22313A" strokeWidth="2" opacity=".25" />
          <path d="M352 288Q390 284 426 288" fill="none" stroke="#22313A" strokeWidth="2" opacity=".25" />
          <text x="386" y="263" textAnchor="middle" className="hd-script hd-cited">
            cited!
          </text>
        </g>
        <path
          d="M346 213c10-16 28-27 48-30"
          fill="none"
          stroke="#FFFCF5"
          strokeWidth="5"
          strokeLinecap="round"
          opacity=".8"
        />
      </g>

      {/* verified check bubble */}
      <g transform="rotate(8 458 198)">
        <circle cx="458" cy="198" r="20" fill="#FFFCF5" stroke="#22313A" strokeWidth="2.4" />
        <path
          d="M448 199l7 7 13-15"
          fill="none"
          stroke="#23633F"
          strokeWidth="3"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </g>

      {/* ask tag with dotted arrow */}
      <g transform="rotate(-5 92 342)">
        <path
          d="M22 316c43-3 86-3 129 0l4 46c-45 3-90 3-136 0z"
          fill="#F3B6A2"
          stroke="#22313A"
          strokeWidth="2.6"
          strokeLinejoin="round"
        />
        <circle cx="38" cy="339" r="6" fill="#FFFCF5" stroke="#22313A" strokeWidth="2" />
        <text x="98" y="346" textAnchor="middle" className="hd-hand" fontSize="21" fill="#1F2D36">
          ask the paper
        </text>
      </g>
      <path
        d="M170 339c22-3 40 0 58 9"
        fill="none"
        stroke="#22313A"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeDasharray="1 8"
      />
      <path
        d="M219 339l10 9-12 6"
        fill="none"
        stroke="#22313A"
        strokeWidth="2.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path d="M319 408c28 4 56 4 84 0" fill="none" stroke="#22313A" strokeWidth="2.2" strokeLinecap="round" opacity=".22" />
    </svg>
  );
}
