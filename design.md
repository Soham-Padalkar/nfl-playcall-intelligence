# NFL Playcall Intelligence design

The nine screens share Hallmark’s Rim theme, adapted for an NFL analysis dashboard.

## Visual system

- Warm near-black canvas, warm white text, and square surfaces separated by hairlines.
- Orange identifies the primary action or current selection. Light blue is the second chart series and the line of scrimmage.
- Use Barlow Condensed for headlines and Barlow for navigation and labels. Use tabular monospace figures for measurements. Both Barlow faces are served locally under the SIL Open Font License.
- Use [tokens.css](static/tokens.css) for the palette and spacing. The simulator mirrors the palette inside its iframe. Streamlit theme values also apply to native widgets and tables.

## Layout

- Keep all nine destinations in the Streamlit sidebar, with the matchup and the two forecast workflows first.
- Lead the predictor with the field. Show the next-call probabilities beside it on wide screens and below it on narrow screens.
- Put the live entry form beside the remaining drive on wide screens, with evaluation below. Stack the form first when space is limited.
- On the live page, show the ball and line to gain on a full-field strip. Use the forecast strip to show the two call probabilities as parts of the same total.
- Keep the field legend, down and distance, ball movement, and clickable player identities together. Put the selected player’s roster photo next to their identity.
- Show recorded evidence in tables and use charts where the underlying data call for them.

## Motion and controls

- Forecast percentages count up briefly when displayed and show the final value immediately under reduced motion. Assistive technology always receives the final value.
- Animate the field when the user requests playback. Give keyboard focus a visible outline.
- Use native Streamlit controls, with their existing validation, empty states, and result messages.
