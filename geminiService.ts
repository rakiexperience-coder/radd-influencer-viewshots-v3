/**
 * RADD Influencer ViewShots App
 * Copyright (c) 2025 Raki AI Digital DEN
 * ALL rights reserved.
 *
 * Licensed under the RADD Proprietary License.
 * Unauthorized copying, modification, distribution, or use
 * of this software, via any medium, is strictly prohibited
 * without prior written permission from Raki AI Digital DEN.
 */

import { GoogleGenAI, Modality } from "@google/genai";
import { fileToGenerativePart } from '../utils/fileUtils';
import type { ShotAngle } from '../types';
import { SHOT_ANGLES, GLOBAL_RULES, SHOT_CONSTRAINTS } from '../constants';

if (!process.env.API_KEY) {
  throw new Error("API_KEY environment variable is not set");
}

const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

export const generateImageVariation = async (
  originalImageFile: File,
  shotAngle: ShotAngle
): Promise<string> => {
  try {
    const selected = SHOT_ANGLES.find(a => a.name === shotAngle.name);
    const angleDescription = selected ? selected.description : "";
    
    const imagePart = await fileToGenerativePart(originalImageFile);
    
    const angleSpecificRules = SHOT_CONSTRAINTS[shotAngle.name] || [];

    const allRules = [
      ...GLOBAL_RULES,
      ...angleSpecificRules,
    ];

    const ENHANCE_BLOCK = `
Before reframing, restore photo quality:
- Denoise and remove compression artifacts.
- Sharpen edges while preserving skin realism.
- Correct lighting and white balance to neutral.
- Restore natural depth, contrast, and texture.
- Maintain true tones (no over-saturation).
Output at high resolution (min 2048px on the longest edge, low compression).
`;

    const RESTORE_BLOCK = `
Before generating, perform fine-detail restoration focused on the subject’s face and fabrics:
- Reconstruct facial clarity, restore eyes, lips, and skin detail while preserving identity 100%.
- Recover texture detail in clothing, jewelry, and hair strands.
- Correct local contrast to bring micro-definition without over-smoothing.
- Ensure restored face blends naturally with surrounding lighting and tone.
- Keep realism; no beautification or artificial makeup.
`;

    const prompt = [
      "Use the uploaded person as the identity reference. Preserve face and outfit 100%.",
      ENHANCE_BLOCK,
      RESTORE_BLOCK,
      "",
      `// GOAL: Create a \"${shotAngle.name}\" shot.`,
      `// STYLE DESCRIPTION: ${angleDescription}`,
      "",
      "// CAMERA FRAMING RULES:",
      ...allRules.filter(r => !r.includes("Do not change lighting")),
      "",
      "Generate a clean, sharp, realistic HD photograph with balanced tone and restored facial clarity."
    ].join("\\n");

    const textPart = { text: prompt };

    const result = await ai.models.generateContent({
      model: 'gemini-2.5-flash-image',
      contents: {
        parts: [imagePart, textPart],
      },
      config: {
          responseModalities: [Modality.IMAGE],
      },
    });

    const firstCandidate = result.candidates?.[0];

    if (!firstCandidate || !firstCandidate.content || !firstCandidate.content.parts) {
        throw new Error("Invalid API response received. No content found.");
    }

    const responseImagePart = firstCandidate.content.parts.find(part => part.inlineData);

    if (responseImagePart?.inlineData) {
        const base64ImageBytes: string = responseImagePart.inlineData.data;
        return `data:${responseImagePart.inlineData.mimeType};base64,${base64ImageBytes}`;
    }
    
    const finishReason = firstCandidate.finishReason;
    const safetyRatings = firstCandidate.safetyRatings;
    
    let errorDetails = `Generation failed. Finish Reason: ${finishReason || 'Unknown'}.`;

    if (safetyRatings && safetyRatings.some(r => r.blocked)) {
        errorDetails += ` Blocked due to safety ratings: ${JSON.stringify(safetyRatings)}.`;
    }

    const responseTextPart = firstCandidate.content.parts.find(part => part.text);
    if (responseTextPart?.text) {
        errorDetails += ` Model response: "${responseTextPart.text}"`;
    }

    throw new Error(errorDetails);

  } catch (error) {
    console.error(`Error generating image for ${shotAngle.name}:`, error);
    if (error instanceof Error) {
        throw new Error(`Failed to generate ${shotAngle.name}: ${error.message}`);
    }
    throw new Error(`An unknown error occurred while generating ${shotAngle.name}.`);
  }
};